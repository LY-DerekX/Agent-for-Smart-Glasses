"""Comprehensive evaluation for the Oraitec Vertical Agent V5 (TarsAgent).

This evaluation script exercises the full TarsAgent functionality including:
- HRV monitoring and wake-up triggering
- Audio-visual environment analysis with causal reasoning
- Enhanced room recognition (bedroom, kitchen, living room)
- Room-specific object detection (bed, couch, refrigerator, etc.)
- Scene graph construction and affective analysis
- Speech recognition and text-to-speech response
- DeepSORT tracking and motion detection
"""

from __future__ import annotations

import importlib.util
import io
import logging
import statistics
import sys
import time
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import speech_recognition as sr


LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "vertical_agent_v5_eval.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8"),
    ],
)
LOGGER = logging.getLogger("TarsAgentEval")


PREVIEW_WINDOW_TITLE = "TarsAgent V5 Evaluation - Live Preview"

VERTICAL_AGENT_PATH = (
    Path(__file__).resolve().parents[2] / "inference" / "Vertical_Agent_V5.py"
)


def _load_vertical_agent() -> ModuleType:
    """Dynamically load the Vertical Agent V5 definitions."""
    if not VERTICAL_AGENT_PATH.exists():
        raise FileNotFoundError(f"Vertical agent module not found: {VERTICAL_AGENT_PATH}")

    spec = importlib.util.spec_from_file_location(
        "vertical_agent_v4", VERTICAL_AGENT_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load Vertical_Agent_V4 module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class FrameInsight:
    """Lightweight record describing what the camera observed for a frame."""

    timestamp: float
    summary: str
    top_counts: Tuple[Tuple[str, float], ...]
    features: Optional[Dict[str, float]] = None


@dataclass
class AudioInsight:
    """Audio snapshot storing ambient volume and a coarse classification."""

    timestamp: float
    volume: float
    label: str
    transcript: Optional[str] = None


@dataclass
class EvaluationSummary:
    """Aggregated results produced after the probe completes."""

    duration_seconds: float
    total_frames: int
    audio_observations: int
    average_volume: float
    predominant_audio_state: str
    speech_ratio: float
    noisy_environment: bool
    top_scene_labels: Tuple[str, ...]
    video_highlights: Tuple[str, ...]
    audio_transcripts: Tuple[str, ...]
    video_summary_text: str
    hrv_wake_count: int = 0
    causal_scene_predictions: Tuple[str, ...] = tuple()
    tracker_type: str = "unknown"
    avg_person_count: float = 0.0
    scene_graph_density: float = 0.0


class TarsAgentEvaluator:
    """Comprehensive evaluation harness for TarsAgent V4."""

    def __init__(
        self,
        sample_duration: float = 15.0,
        hrv_threshold: int = 110,
        batch_time: int = 10,
        tracker_type: str = "deepsort",
        show_preview: bool = True,
    ) -> None:
        self.sample_duration = sample_duration
        self.hrv_threshold = hrv_threshold
        self.batch_time = batch_time
        self.tracker_type = tracker_type
        self.show_preview = show_preview

        vertical_agent = _load_vertical_agent()

        # Initialize TarsAgent components individually for testing
        LOGGER.info(f"Initializing TarsAgent with tracker={tracker_type}, HRV threshold={hrv_threshold}")
        self.video_stream = vertical_agent.VideoStream(fps=20, resolution_scale=1, use_grayscale=False)
        self.audio_stream = vertical_agent.AudioStream()
        self.hrv_stream = vertical_agent.HRVStream(ble_address=None)  # Dummy mode
        self.visual_pipeline = vertical_agent.VisualPerceptionPipeline(
            tracker_type=tracker_type,
            use_stream_predict=True,
            smoothing_alpha=0.2,
            keyframe_min_interval=0.3,  # 降低到0.3秒，确保10秒内获取更多关键帧
            yolo_imgsz=400,
        )
        self.causal_reasoner = vertical_agent.CausalSceneReasoner()
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = True

        self._window_open = False
        self._frame_insights: List[FrameInsight] = []
        self._frame_timestamps: List[float] = []
        self._audio_insights: List[AudioInsight] = []
        self._causal_predictions: List[str] = []
        self._hrv_wake_count: int = 0
        self._last_audio_label: Optional[str] = None
        self._last_audio_volume: Optional[float] = None
        self._last_visual_summary: Optional[str] = None
        self._last_visual_features: Optional[Dict[str, float]] = None
        self._volume_gain = 80.0

    @staticmethod
    def _format_timestamp(ts: float) -> str:
        """Return a human-readable timestamp for logging."""

        return time.strftime("%H:%M:%S", time.localtime(ts))


    def _monitor_hrv_and_trigger(self) -> None:
        """Simulate HRV monitoring and trigger wake-up events."""
        hrv_history: List[float] = []
        start_time = time.time()

        # Trigger synthetic HRV spike after 1 second (like TarsAgent does)
        trigger_time = start_time + 1.0
        triggered = False

        while time.time() < start_time + self.sample_duration:
            ts, payload = self.hrv_stream.read()
            if payload and payload.get("hr"):
                hr = payload["hr"]
                hrv_history.append(hr)
                hrv_history = hrv_history[-5:]

                if len(hrv_history) == 5 and sum(h > self.hrv_threshold for h in hrv_history) >= 4:
                    self._hrv_wake_count += 1
                    LOGGER.info(f"HRV wake-up triggered! Count={self._hrv_wake_count}, HR={hr:.1f}")

            # Trigger synthetic spike if not done yet
            if not triggered and time.time() >= trigger_time:
                self.hrv_stream.trigger_sudden_change(duration_sec=2.0, target_range=(120.0, 140.0))
                triggered = True
                LOGGER.info("Synthetic HRV spike triggered for testing")

            time.sleep(0.05)

    def _sample_batch(self) -> Tuple[List[np.ndarray], List[float], bytes]:
        """Collect a batch of frames and audio like TarsAgent does."""
        frames: List[np.ndarray] = []
        timestamps: List[float] = []
        pcm_frames: List[bytes] = []
        micro_frames: List[np.ndarray] = []
        micro_ts: List[float] = []
        last_flush = time.time()
        MICRO_BATCH = 4

        start_time = time.time()
        while time.time() - start_time < self.batch_time:
            ts_frame, frame = self.video_stream.read()
            if frame is not None:
                ts_val = ts_frame if ts_frame is not None else time.time()
                frames.append(frame)
                timestamps.append(ts_val)
                micro_frames.append(frame)
                micro_ts.append(ts_val)

                if len(micro_frames) >= MICRO_BATCH or (time.time() - last_flush) > 0.25:
                    if self.visual_pipeline.use_stream_predict:
                        self.visual_pipeline.process_stream(micro_frames, micro_ts)
                    else:
                        for f, ts in zip(micro_frames, micro_ts):
                            self.visual_pipeline.update_with_frame(f, ts)
                    micro_frames, micro_ts = [], []
                    last_flush = time.time()

            ts_audio, pcm16 = self.audio_stream.read()
            if pcm16 is not None:
                pcm_frames.append(pcm16)
            time.sleep(0.01)

        # Flush remaining micro-batch
        if micro_frames:
            if self.visual_pipeline.use_stream_predict:
                self.visual_pipeline.process_stream(micro_frames, micro_ts)
            else:
                for f, ts in zip(micro_frames, micro_ts):
                    self.visual_pipeline.update_with_frame(f, ts)

        # Combine audio into WAV
        wav_bytes = b""
        if pcm_frames:
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as wav_writer:
                wav_writer.setnchannels(self.audio_stream.channel)
                wav_writer.setsampwidth(2)
                wav_writer.setframerate(self.audio_stream.sampling_rate)
                wav_writer.writeframes(b"".join(pcm_frames))
            wav_bytes = buffer.getvalue()

        self._frame_timestamps.extend(timestamps)
        if timestamps:
            time_span = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0
            LOGGER.info(f"Collected {len(frames)} raw frames over {time_span:.2f}s time span")
        return frames, timestamps, wav_bytes

    def _analyze_environment(self, frames: List[np.ndarray], timestamps: List[float], wav_bytes: bytes) -> Dict[str, Any]:
        """Perform environment analysis with causal reasoning like TarsAgent."""
        if timestamps:
            t0, t1 = timestamps[0], timestamps[-1]
        else:
            t0, t1 = 0.0, 0.0

        video_text, video_feats = self.visual_pipeline.summarize_window(t0, t1)
        cache_size = len(self.visual_pipeline.cache) if hasattr(self.visual_pipeline, 'cache') else 0
        LOGGER.info(f"Visual pipeline cache contains {cache_size} keyframes")

        # Extract audio features
        audio_feats: Dict[str, Any] = {}
        if wav_bytes:
            try:
                vertical_agent = _load_vertical_agent()
                audio_feats = vertical_agent.extract_audio_features_from_wav_bytes(wav_bytes)
                LOGGER.info(f"Audio features: loudness={audio_feats.get('A_loudness_rms', 0):.4f}, "
                           f"speech_ratio={audio_feats.get('A_speech_ratio', 0):.2f}")
            except Exception as exc:
                LOGGER.warning(f"Audio feature extraction failed: {exc}")

        # Speech recognition
        asr_text = ""
        if wav_bytes:
            try:
                with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
                    audio = self.recognizer.record(source)
                    asr_text = self.recognizer.recognize_google(audio)
                    if asr_text:
                        LOGGER.info(f"ASR transcript: {asr_text}")
            except Exception:
                pass

        # Causal reasoning
        causal_out = self.causal_reasoner.predict_with_explanations(video_feats, audio_feats)
        causal_scene = causal_out.get("scene", "unknown")
        causal_prob = causal_out.get("prob", 0.0)
        self._causal_predictions.append(f"{causal_scene}@{causal_prob:.2f}")

        # Enhanced room recognition logging
        LOGGER.info("=" * 80)
        LOGGER.info("🎯 CAUSAL SCENE REASONING RESULTS")
        LOGGER.info("=" * 80)
        LOGGER.info(f"Predicted Scene: {causal_scene.upper()}")
        LOGGER.info(f"Confidence: {causal_prob:.1%}")
        LOGGER.info("")

        # Show room-specific object detection results
        bedroom_hits = video_feats.get("bedroom_hits_total", 0)
        living_room_hits = video_feats.get("living_room_hits_total", 0)
        kitchen_hits = video_feats.get("kitchen_hits_total", 0)
        home_hits = video_feats.get("home_hits_total", 0)

        LOGGER.info("Room-Specific Object Detection:")
        LOGGER.info(f"  🛏️  Bedroom objects (bed): {bedroom_hits}")
        LOGGER.info(f"  🛋️  Living room objects (couch/sofa): {living_room_hits}")
        LOGGER.info(f"  🍳 Kitchen objects (refrigerator/oven): {kitchen_hits}")
        LOGGER.info(f"  🏠 General home objects: {home_hits}")
        LOGGER.info("")

        # Show all scene probabilities
        all_scores = causal_out.get("all_scores", {})
        if all_scores:
            LOGGER.info("All Scene Probabilities:")
            sorted_scenes = sorted(all_scores.items(), key=lambda x: x[1]["prob"], reverse=True)
            for scene_name, scene_data in sorted_scenes[:5]:  # Top 5
                prob = scene_data["prob"]
                marker = "👉" if scene_name == causal_scene else "  "
                LOGGER.info(f"  {marker} {scene_name:20s}: {prob:6.1%}")
            LOGGER.info("")

        # Show top contributing features
        top_causes = causal_out.get("top_causes", [])
        if top_causes:
            LOGGER.info("Top Contributing Features:")
            for i, cause in enumerate(top_causes[:3], 1):  # Top 3
                feat_name = cause.get("feature", "unknown")
                description = cause.get("description", feat_name)
                delta = cause.get("delta", 0.0)
                value = cause.get("value", 0.0)
                LOGGER.info(f"  {i}. {description}")
                LOGGER.info(f"     Feature: {feat_name}, Value: {value:.2f}, Contribution: +{delta:.2f}")
            LOGGER.info("")

        # Show counterfactuals (what-if analysis)
        counterfactuals = causal_out.get("counterfactuals", [])
        if counterfactuals:
            LOGGER.info("Counterfactual Analysis (What if we remove each feature?):")
            for cf in counterfactuals[:3]:  # Top 3
                feat_name = cf.get("feature", "unknown")
                description = cf.get("description", feat_name)
                prob_after = cf.get("prob_after", 0.0)
                delta = cf.get("delta", 0.0)
                LOGGER.info(f"  Without '{description}': {prob_after:.1%} (change: {delta:+.1%})")
            LOGGER.info("")

        LOGGER.info("=" * 80)
        LOGGER.info(f"Video summary: {video_text}")
        LOGGER.info("=" * 80)

        # Store visual insights from cache (all keyframes)
        if hasattr(self.visual_pipeline, 'cache') and self.visual_pipeline.cache:
            for keyframe in self.visual_pipeline.cache:
                summary = (
                    f"scene={keyframe.get('scene_type', 'unknown')}, "
                    f"people~{keyframe.get('person_count', 0):.1f}, "
                    f"density~{keyframe.get('social_density', 0):.2f}, "
                    f"screen~{keyframe.get('screen_dominance', 0):.2f}, "
                    f"valence~{keyframe.get('valence', 0):.2f}, "
                    f"arousal~{keyframe.get('arousal', 0):.2f}"
                )
                self._frame_insights.append(
                    FrameInsight(
                        timestamp=keyframe.get('ts', t1),
                        summary=summary,
                        top_counts=tuple(),
                        features=keyframe,
                    )
                )
        elif video_feats:
            # Fallback: store window summary if no cache
            summary = self._format_visual_summary(video_feats)
            self._frame_insights.append(
                FrameInsight(
                    timestamp=t1,
                    summary=summary,
                    top_counts=tuple(),
                    features=video_feats,
                )
            )

        # Store audio insights
        if audio_feats:
            volume = audio_feats.get("A_loudness_rms", 0.0)
            speech_ratio = audio_feats.get("A_speech_ratio", 0.0)
            label = "speech" if speech_ratio > 0.3 else ("ambient" if volume > 0.015 else "silence")
            self._audio_insights.append(
                AudioInsight(
                    timestamp=t1,
                    volume=volume,
                    label=label,
                    transcript=asr_text if asr_text else None,
                )
            )

        return {
            "video": video_feats,
            "audio": audio_feats,
            "asr": asr_text,
            "causal": causal_out,
            "video_text": video_text,
        }

    def _format_visual_summary(self, feats: Dict[str, float]) -> str:
        scene = feats.get("scene_type_mode", "unknown")
        people = feats.get("person_count_mean", 0.0)
        density = feats.get("social_density_mean", 0.0)
        screen = feats.get("screen_dominance_mean", 0.0)
        valence = feats.get("valence_mean", 0.0)
        arousal = feats.get("arousal_mean", 0.0)
        return (
            f"scene={scene}, people~{people:.1f}, density~{density:.2f}, "
            f"screen~{screen:.2f}, valence~{valence:.2f}, arousal~{arousal:.2f}"
        )

    def run(self) -> EvaluationSummary:
        """Execute comprehensive TarsAgent evaluation."""

        LOGGER.info("=" * 80)
        LOGGER.info("TarsAgent V5 Comprehensive Evaluation")
        LOGGER.info("=" * 80)
        LOGGER.info("")
        LOGGER.info("This evaluation will test:")
        LOGGER.info("  ✅ HRV monitoring and wake-up triggering")
        LOGGER.info("  ✅ Enhanced room recognition (bedroom, kitchen, living room)")
        LOGGER.info("  ✅ Room-specific object detection (bed, couch, refrigerator, etc.)")
        LOGGER.info("  ✅ Causal scene reasoning with explanations")
        LOGGER.info("  ✅ Audio-visual environment analysis")
        LOGGER.info("  ✅ Speech recognition (ASR)")
        LOGGER.info("  ✅ DeepSORT/IOU tracking")
        LOGGER.info("")
        LOGGER.info("💡 Tips for better room recognition:")
        LOGGER.info("  - Bedroom: Position camera to show your bed")
        LOGGER.info("  - Living room: Show your couch or sofa")
        LOGGER.info("  - Kitchen: Show refrigerator, oven, or microwave")
        LOGGER.info("  - Ensure good lighting and clear view of furniture/appliances")
        LOGGER.info("")
        LOGGER.info("Press Ctrl+C to abort.")
        LOGGER.info("=" * 80)
        LOGGER.info("")
        start_time = time.time()

        self._frame_insights.clear()
        self._frame_timestamps.clear()
        self._audio_insights.clear()
        self._causal_predictions.clear()
        self._hrv_wake_count = 0

        self.video_stream.start()
        self.audio_stream.start()

        # Give video stream time to warm up and fill queue
        LOGGER.info("Warming up video stream...")
        time.sleep(0.5)

        # Start HRV monitoring in background
        import threading
        hrv_thread = threading.Thread(target=self._monitor_hrv_and_trigger, daemon=True)
        hrv_thread.start()

        try:
            # Wait for first HRV wake-up (should happen after ~1 second synthetic spike)
            LOGGER.info("Waiting for HRV wake-up event...")
            time.sleep(2.0)  # Give time for HRV spike to trigger

            # Collect batch of frames and audio
            LOGGER.info(f"Collecting {self.batch_time}s batch of audio/video data...")
            frames, timestamps, wav_bytes = self._sample_batch()

            # Analyze environment with causal reasoning
            LOGGER.info("Analyzing environment with causal reasoning...")
            analysis = self._analyze_environment(frames, timestamps, wav_bytes)

        except KeyboardInterrupt:
            LOGGER.info("Evaluation interrupted by user; compiling partial results...")
        finally:
            self.video_stream.stop()
            self.audio_stream.stop()
            self.hrv_stream.stop()
            if self.show_preview and self._window_open:
                try:
                    cv2.destroyWindow(PREVIEW_WINDOW_TITLE)
                except cv2.error:
                    pass
                self._window_open = False

        duration = time.time() - start_time
        audio_labels = [entry.label for entry in self._audio_insights]
        label_counts = Counter(audio_labels)
        predominant_label = label_counts.most_common(1)[0][0] if label_counts else "unknown"
        speech_ratio = (
            label_counts.get("speech", 0) / len(audio_labels) if audio_labels else 0.0
        )
        average_volume = (
            statistics.fmean(entry.volume for entry in self._audio_insights)
            if self._audio_insights
            else 0.0
        )

        noisy_environment = speech_ratio >= 0.5 or average_volume > 0.1

        if self._frame_timestamps:
            t0, t1 = self._frame_timestamps[0], self._frame_timestamps[-1]
        else:
            t0 = t1 = start_time
        window_summary, window_features = self.visual_pipeline.summarize_window(t0, t1)
        scene_mode = window_features.get("scene_type_mode") if isinstance(window_features, dict) else None
        top_scene_labels = (scene_mode,) if scene_mode else tuple()

        # Extract scene graph metrics
        avg_person_count = window_features.get("person_count_mean", 0.0) if window_features else 0.0
        scene_graph_density = window_features.get("social_density_mean", 0.0) if window_features else 0.0

        video_highlights = tuple(
            f"{self._format_timestamp(insight.timestamp)} - {insight.summary}"
            for insight in self._frame_insights[-5:]
            if insight.summary
        )

        transcripts_with_text = [
            insight
            for insight in self._audio_insights
            if insight.transcript and insight.transcript.strip()
        ]
        audio_transcripts = tuple(
            f"{self._format_timestamp(insight.timestamp)} - {insight.transcript.strip()}"
            for insight in transcripts_with_text[-5:]
        )

        summary = EvaluationSummary(
            duration_seconds=duration,
            total_frames=len(self._frame_insights),
            audio_observations=len(self._audio_insights),
            average_volume=average_volume,
            predominant_audio_state=predominant_label,
            speech_ratio=speech_ratio,
            noisy_environment=noisy_environment,
            top_scene_labels=top_scene_labels,
            video_highlights=video_highlights,
            audio_transcripts=audio_transcripts,
            video_summary_text=window_summary,
            hrv_wake_count=self._hrv_wake_count,
            causal_scene_predictions=tuple(self._causal_predictions),
            tracker_type=self.tracker_type,
            avg_person_count=avg_person_count,
            scene_graph_density=scene_graph_density,
        )

        LOGGER.info(
            "TarsAgent evaluation complete: duration=%s, frames=%s, audio_samples=%s, "
            "hrv_wakes=%s, causal_predictions=%s, tracker=%s",
            f"{summary.duration_seconds:.2f}s",
            summary.total_frames,
            summary.audio_observations,
            summary.hrv_wake_count,
            len(summary.causal_scene_predictions),
            summary.tracker_type,
        )

        return summary

    @staticmethod
    def render_report(summary: EvaluationSummary) -> str:
        """Create a comprehensive report for TarsAgent V5 evaluation."""

        top_scenes = "None" if not summary.top_scene_labels else ", ".join(summary.top_scene_labels)
        causal_scenes = "None" if not summary.causal_scene_predictions else ", ".join(summary.causal_scene_predictions)

        lines = [
            "\n" + "=" * 80,
            "TarsAgent V5 Evaluation Report",
            "=" * 80,
            f"Duration                : {summary.duration_seconds:.1f} s",
            f"Tracker type            : {summary.tracker_type}",
            "",
            "--- HRV Monitoring ---",
            f"HRV wake-up events      : {summary.hrv_wake_count}",
            "",
            "--- Visual Analysis ---",
            f"Frames analyzed         : {summary.total_frames}",
            f"Avg person count        : {summary.avg_person_count:.2f}",
            f"Scene graph density     : {summary.scene_graph_density:.3f}",
            f"Dominant scene (CLIP)   : {top_scenes}",
            f"Video summary           : {summary.video_summary_text}",
            "",
            "--- Audio Analysis ---",
            f"Audio samples processed : {summary.audio_observations}",
            f"Average volume          : {summary.average_volume:.3f}",
            f"Predominant state       : {summary.predominant_audio_state}",
            f"Speech ratio            : {summary.speech_ratio:.2%}",
            f"Environment assessment  : {'Noisy' if summary.noisy_environment else 'Calm'}",
            "",
            "--- Causal Scene Reasoning ---",
            f"Causal predictions      : {causal_scenes}",
            "",
            "💡 Note: Detailed room recognition results (bedroom/kitchen/living room)",
            "   with object detection and counterfactual analysis are shown above",
            "   in the real-time analysis output.",
        ]

        return "\n".join(lines)


def main() -> None:
    """Main entry point for TarsAgent V5 evaluation."""
    evaluator = TarsAgentEvaluator(
        sample_duration=15.0,
        hrv_threshold=110,
        batch_time=10,
        tracker_type="deepsort",  # Use "iou" for faster testing
        show_preview=False,
    )
    summary = evaluator.run()
    report = TarsAgentEvaluator.render_report(summary)
    print(report)
    LOGGER.info("\n%s", report)


if __name__ == "__main__":
    main()
