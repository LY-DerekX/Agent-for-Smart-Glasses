"""Empathic audio-visual probe for the Oraitec vertical agent.

This evaluation script exercises the audio (microphone) and visual (camera) sensing
capabilities exposed by `agent-core/inference/Vertical_Agent_V3.py`. It samples
frames and audio snippets from the local hardware, runs YOLOv11n-based scene
statistics, and summarises the surrounding context alongside simple ambient audio
signals.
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


LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "vertical_agent_av_probe.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8"),
    ],
)
LOGGER = logging.getLogger("EmpathicAVProbe")


PREVIEW_WINDOW_TITLE = "Empathic A/V Probe - Live Preview"

VERTICAL_AGENT_PATH = (
    Path(__file__).resolve().parents[2] / "inference" / "Vertical_Agent_V3.py"
)


def _load_vertical_agent() -> ModuleType:
    """Dynamically load the Vertical Agent V3 definitions."""
    if not VERTICAL_AGENT_PATH.exists():
        raise FileNotFoundError(f"Vertical agent module not found: {VERTICAL_AGENT_PATH}")

    spec = importlib.util.spec_from_file_location(
        "vertical_agent_v3", VERTICAL_AGENT_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load Vertical_Agent_V3 module")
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


class EmpathicAVProbe:
    """Coordinates acquisition of audio/video samples and distils insights."""

    def __init__(
        self,
        sample_duration: float = 15.0,
        frame_sampling_hz: float = 2.0,
        top_k_visual: int = 3,
        show_preview: bool = True,
    ) -> None:
        if frame_sampling_hz <= 0:
            raise ValueError("frame_sampling_hz must be > 0")

        self.sample_duration = sample_duration
        self.frame_interval = 1.0 / frame_sampling_hz
        self.top_k_visual = max(int(top_k_visual), 1)
        self.show_preview = show_preview

        vertical_agent = _load_vertical_agent()
        fps_setting = max(int(round(frame_sampling_hz)), 1)
        self.video_stream = vertical_agent.VideoStream(
            fps=fps_setting, resolution_scale=1, use_grayscale=False
        )
        self.audio_stream = vertical_agent.AudioStream()
        LOGGER.info("Initializing visual perception pipeline with DeepSORT tracker.")
        self.visual_pipeline = vertical_agent.VisualPerceptionPipeline(
            tracker_type="deepsort",
            use_stream_predict=True,
            smoothing_alpha=0.2,
            keyframe_min_interval=0.3,
        )
        self.recognizer = sr.Recognizer()
        # 降低能量阈值，提高对小声音的敏感度
        self.recognizer.energy_threshold = 300  # 默认值通常是 300-4000
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.dynamic_energy_adjustment_damping = 0.15
        self.recognizer.dynamic_energy_ratio = 1.5
        self._volume_gain = 80.0  # 从 25.0 提高到 80.0

        self._window_open = False

        self._frame_insights: List[FrameInsight] = []
        self._frame_timestamps: List[float] = []
        self._audio_insights: List[AudioInsight] = []
        self._last_audio_label: Optional[str] = None
        self._last_audio_volume: Optional[float] = None
        self._last_visual_summary: Optional[str] = None
        self._last_visual_features: Optional[Dict[str, float]] = None
        self._last_cache_size = 0

    @staticmethod
    def _format_timestamp(ts: float) -> str:
        """Return a human-readable timestamp for logging."""

        return time.strftime("%H:%M:%S", time.localtime(ts))

    @staticmethod
    def _format_counts(counts: Tuple[Tuple[str, float], ...]) -> str:
        """Convert top detection counts into a compact textual summary."""

    def _format_visual_summary(self, feats: Dict[str, float]) -> str:
        scene = feats.get("scene_type", "unknown")
        people = feats.get("person_count", 0.0)
        density = feats.get("social_density", 0.0)
        screen = feats.get("screen_dominance", 0.0)
        natural = feats.get("naturalness_index", 0.0)
        valence = feats.get("valence", 0.0)
        arousal = feats.get("arousal", 0.0)
        return (
            f"scene={scene}, people~{people:.1f}, density~{density:.2f}, "
            f"screen~{screen:.2f}, natural~{natural:.1f}, valence~{valence:.2f}, arousal~{arousal:.2f}"
        )

    def _latest_visual_snapshot(self) -> Tuple[Optional[str], Tuple[Tuple[str, float], ...], Optional[Dict[str, float]]]:
        feats: Optional[Dict[str, float]] = None
        cache = getattr(self.visual_pipeline, "cache", None)
        if cache:
            feats = cache[-1]
        elif self._last_visual_features is not None:
            feats = self._last_visual_features
        if feats is None:
            return None, tuple(), None
        summary = self._format_visual_summary(feats)
        metrics = [
            ("person", float(feats.get("person_count", 0.0))),
            ("screen", float(feats.get("screen_dominance", 0.0))),
            ("natural", float(feats.get("naturalness_index", 0.0))),
            ("density", float(feats.get("social_density", 0.0))),
        ]
        metrics = [m for m in metrics if m[1] > 0.0]
        metrics.sort(key=lambda item: item[1], reverse=True)
        counts = tuple(metrics[: self.top_k_visual])
        self._last_visual_summary = summary
        self._last_visual_features = dict(feats)
        return summary, counts, self._last_visual_features

        if not counts:
            return "No detections"
        return ", ".join(f"{label} ({count:.1f})" for label, count in counts)


    def _calculate_volume(self, wav_bytes: bytes) -> float:
        """Estimate RMS volume from a short WAV segment and apply calibration."""

        if not wav_bytes:
            return 0.0
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav_reader:
            frames = wav_reader.readframes(wav_reader.getnframes())
        if not frames:
            return 0.0
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return 0.0
        samples /= 32768.0
        rms = float(np.sqrt(np.mean(np.square(samples))))
        calibrated = min(1.0, rms * self._volume_gain)
        return calibrated

    def _pcm16_to_wav(self, pcm_bytes: bytes) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_writer:
            wav_writer.setnchannels(self.audio_stream.channel)
            wav_writer.setsampwidth(2)
            wav_writer.setframerate(self.audio_stream.sampling_rate)
            wav_writer.writeframes(pcm_bytes)
        return buffer.getvalue()

    @staticmethod
    def _classify_volume(volume: float) -> str:
        """Roughly categorise audio volume into silence/ambient/speech/loud."""
        # 降低阈值以提高灵敏度
        if volume >= 0.15:
            return "loud"
        if volume >= 0.03:  # 从 0.08 降低到 0.03
            return "speech"
        if volume >= 0.005:  # 从 0.015 降低到 0.005
            return "ambient"
        return "silence"

    def _render_preview(
        self,
        frame: np.ndarray,
        summary: Optional[str],
        counts: Tuple[Tuple[str, float], ...],
        audio_label: Optional[str],
        audio_volume: Optional[float],
    ) -> None:
        overlay = frame.copy()
        lines: List[str] = ["Live capture"]

        if summary:
            trimmed = summary if len(summary) <= 60 else summary[:57] + "..."
            lines.append(f"Video: {trimmed}")
        elif counts:
            lines.append(f"Video: {self._format_counts(counts)}")
        else:
            lines.append("Video: awaiting sample")

        if audio_label is not None and audio_volume is not None:
            lines.append(f"Audio: {audio_label} (vol {audio_volume:.3f})")
        elif audio_label is not None:
            lines.append(f"Audio: {audio_label}")
        else:
            lines.append("Audio: awaiting sample")

        for idx, text in enumerate(lines):
            cv2.putText(
                overlay,
                text,
                (12, 26 + 24 * idx),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow(PREVIEW_WINDOW_TITLE, overlay)
        cv2.waitKey(1)
        self._window_open = True

    def _sample_once(self) -> None:
        """Capture a single audio/video sample and append to the insight buffers."""

        timestamp = time.time()
        frame_summary: Optional[str] = None
        counts: Tuple[Tuple[str, float], ...] = tuple()
        display_frame: Optional[np.ndarray] = None

        frame_timestamp, frame = self.video_stream.read()
        visual_features: Optional[Dict[str, float]] = None
        if frame is not None:
            display_frame = frame.copy()
            ts = frame_timestamp or timestamp
            self._frame_timestamps.append(ts)
            try:
                self.visual_pipeline.update_with_frame(frame, ts)
                snapshot_summary, snapshot_counts, visual_features = self._latest_visual_snapshot()
                if snapshot_summary:
                    frame_summary = snapshot_summary
                if snapshot_counts:
                    counts = snapshot_counts
                if snapshot_summary and visual_features is not None:
                    is_new = not self._frame_insights or self._frame_insights[-1].features != visual_features
                    if is_new:
                        self._frame_insights.append(
                            FrameInsight(
                                timestamp=ts,
                                summary=snapshot_summary,
                                top_counts=snapshot_counts,
                                features=visual_features,
                            )
                        )
                        LOGGER.info(
                            "Visual summary %s -> %s",
                            self._format_timestamp(ts),
                            snapshot_summary,
                        )
            except Exception as exc:  # pragma: no cover - defensive path
                LOGGER.warning("Failed to process visual frame: %s", exc)


        audio_timestamp, audio_chunk = self.audio_stream.read()
        audio_label: Optional[str] = None
        audio_volume: Optional[float] = None
        transcript: Optional[str] = None
        if audio_chunk is not None:
            try:
                wav_bytes = self._pcm16_to_wav(audio_chunk)
                audio_volume = self._calculate_volume(wav_bytes)
                audio_label = self._classify_volume(audio_volume)
                # 在 speech 和 ambient 级别都尝试语音识别
                if audio_label in ("speech", "ambient"):
                    try:
                        with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
                            # 对环境音进行适应性调整
                            self.recognizer.adjust_for_ambient_noise(source, duration=0.1)
                            audio = self.recognizer.record(source)
                            transcript = self.recognizer.recognize_google(audio, language="zh-CN")
                            if transcript:
                                LOGGER.info(
                                    "Audio transcript [zh] %s -> %s",
                                    self._format_timestamp(audio_timestamp or timestamp),
                                    transcript,
                                )
                    except sr.UnknownValueError:
                        # 如果中文识别失败，尝试英文
                        try:
                            with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
                                audio = self.recognizer.record(source)
                                transcript = self.recognizer.recognize_google(audio)
                                if transcript:
                                    LOGGER.info(
                                        "Audio transcript [en] %s -> %s",
                                        self._format_timestamp(audio_timestamp or timestamp),
                                        transcript,
                                    )
                        except sr.UnknownValueError:
                            LOGGER.debug(
                                "No speech recognized in %s sample (vol=%.3f)",
                                audio_label,
                                audio_volume,
                            )
                        except sr.RequestError as exc:
                            LOGGER.warning("Speech API error: %s", exc)
                    except sr.RequestError as exc:
                        LOGGER.warning("Speech API error: %s", exc)
            except sr.UnknownValueError:
                transcript = None
            except sr.RequestError as exc:
                LOGGER.warning("Speech recognition unavailable: %s", exc)
            except Exception as exc:  # pragma: no cover - dependency or device quirks
                LOGGER.warning("Failed to process audio sample: %s", exc)

            self._audio_insights.append(
                AudioInsight(
                    timestamp=audio_timestamp or timestamp,
                    volume=audio_volume or 0.0,
                    label=audio_label or "unknown",
                    transcript=transcript,
                )
            )
            if audio_label is not None:
                self._last_audio_label = audio_label
            if audio_volume is not None:
                self._last_audio_volume = audio_volume
        current_audio_label = (
            audio_label if audio_label is not None else self._last_audio_label
        )
        current_audio_volume = (
            audio_volume if audio_volume is not None else self._last_audio_volume
        )

        if self.show_preview and display_frame is not None:
            self._render_preview(
                display_frame, frame_summary, counts, current_audio_label, current_audio_volume
            )

    def run(self) -> EvaluationSummary:
        """Execute the probe and return a structured summary of the findings."""

        LOGGER.info(
            "Starting empathic A/V probe - speak or play background noise to test the noise "
            "classifier. Press Ctrl+C to abort."
        )
        start_time = time.time()
        deadline = start_time + self.sample_duration

        self._frame_insights.clear()
        self._frame_timestamps.clear()
        self._audio_insights.clear()
        self._last_audio_label = None
        self._last_audio_volume = None
        self._last_visual_summary = None
        self._last_visual_features = None

        self.video_stream.start()
        self.audio_stream.start()

        try:
            while time.time() < deadline:
                self._sample_once()
                time.sleep(self.frame_interval)
        except KeyboardInterrupt:
            LOGGER.info("Probe interrupted by user; compiling partial results...")
        finally:
            self.video_stream.stop()
            self.audio_stream.stop()
            if self.show_preview and self._window_open:
                try:
                    cv2.destroyWindow(PREVIEW_WINDOW_TITLE)
                except cv2.error as exc:  # pragma: no cover - headless environments
                    LOGGER.debug("Preview window teardown skipped: %s", exc)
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
        self.visual_pipeline.reset_cache()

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
        )

        LOGGER.info(
            "Probe complete: duration=%s, frames=%s, audio_samples=%s, predominant=%s, "
            "speech_ratio=%.2f, noisy=%s",
            f"{summary.duration_seconds:.2f}s",
            summary.total_frames,
            summary.audio_observations,
            summary.predominant_audio_state,
            summary.speech_ratio,
            summary.noisy_environment,
        )

        return summary

    @staticmethod
    def render_report(summary: EvaluationSummary) -> str:
        """Create a concise textual report from an evaluation summary."""

        top_scenes = "None" if not summary.top_scene_labels else ", ".join(summary.top_scene_labels)
        lines = [
            "\n=== Empathic A/V Probe Report ===",
            f"Duration                : {summary.duration_seconds:.1f} s",
            f"Frames analysed         : {summary.total_frames}",
            f"Audio samples processed : {summary.audio_observations}",
            f"Average volume          : {summary.average_volume:.3f}",
            f"Predominant state       : {summary.predominant_audio_state}",
            f"Speech ratio            : {summary.speech_ratio:.2%}",
            f"Environment assessment  : {'Noisy' if summary.noisy_environment else 'Calm'}",
            f"Dominant scene labels   : {top_scenes}",
            f"Video summary           : {summary.video_summary_text}",
            "",
            "Video highlights:",
        ]
        if summary.video_highlights:
            lines.extend(f"  - {entry}" for entry in summary.video_highlights)
        else:
            lines.append("  - None observed")

        lines.append("")
        lines.append("Audio transcripts:")
        if summary.audio_transcripts:
            lines.extend(f"  - {entry}" for entry in summary.audio_transcripts)
        else:
            lines.append("  - None captured")

        return "\n".join(lines)


def main() -> None:
    probe = EmpathicAVProbe(sample_duration=15.0, frame_sampling_hz=2.0, top_k_visual=3)
    summary = probe.run()
    report = EmpathicAVProbe.render_report(summary)
    print(report)
    LOGGER.info("\n%s", report)


if __name__ == "__main__":
    main()
