"""Test script for enhanced room recognition (bedroom, kitchen, living room).

This script tests the improved Vertical_Agent_V5 with:
1. Enhanced CLIP scene classification
2. Room-specific object detection (bed, couch, refrigerator, etc.)
3. Causal reasoning with CLIP prior fusion
4. Real-time camera and microphone input
"""

import sys
import time
import logging
import importlib.util
from pathlib import Path

# Dynamically load Vertical_Agent_V5
VERTICAL_AGENT_PATH = Path(__file__).resolve().parents[1] / "inference" / "Vertical_Agent_V5.py"

if not VERTICAL_AGENT_PATH.exists():
    raise FileNotFoundError(f"Vertical_Agent_V5.py not found at {VERTICAL_AGENT_PATH}")

spec = importlib.util.spec_from_file_location("vertical_agent_v5", VERTICAL_AGENT_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError("Unable to load Vertical_Agent_V5 module")
va = importlib.util.module_from_spec(spec)
spec.loader.exec_module(va)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
LOGGER = logging.getLogger("RoomRecognitionTest")


def main():
    """Test room recognition with live camera and microphone."""
    
    LOGGER.info("=" * 80)
    LOGGER.info("Enhanced Room Recognition Test - Vertical Agent V5")
    LOGGER.info("=" * 80)
    LOGGER.info("")
    LOGGER.info("This test will:")
    LOGGER.info("  1. Capture video from your camera for 15 seconds")
    LOGGER.info("  2. Capture audio from your microphone")
    LOGGER.info("  3. Detect room-specific objects (bed, couch, refrigerator, etc.)")
    LOGGER.info("  4. Use CLIP to classify the scene")
    LOGGER.info("  5. Apply causal reasoning to predict: bedroom, kitchen, or living room")
    LOGGER.info("")
    LOGGER.info("Please position your camera to show:")
    LOGGER.info("  - Bedroom: Show your bed")
    LOGGER.info("  - Living room: Show your couch/sofa")
    LOGGER.info("  - Kitchen: Show your refrigerator or oven")
    LOGGER.info("")
    LOGGER.info("Press Ctrl+C to stop early")
    LOGGER.info("=" * 80)
    LOGGER.info("")
    
    # Initialize components
    LOGGER.info("Initializing video stream...")
    video_stream = va.VideoStream(fps=10, resolution_scale=1.0, use_grayscale=False)
    video_stream.start()
    
    LOGGER.info("Initializing audio stream...")
    audio_stream = va.AudioStream()
    audio_stream.start()
    
    LOGGER.info("Initializing visual perception pipeline with YOLOv12s...")
    visual_pipeline = va.VisualPerceptionPipeline(
        tracker_type="iou",  # Use simple IOU tracker for faster testing
        use_stream_predict=True,
        keyframe_min_interval=0.5,  # Process keyframes every 0.5 seconds
        yolo_imgsz=640,  # Higher resolution for better object detection
    )
    
    LOGGER.info("Initializing causal scene reasoner...")
    causal_reasoner = va.CausalSceneReasoner()
    
    LOGGER.info("")
    LOGGER.info("Starting data collection for 15 seconds...")
    LOGGER.info("")
    
    # Collect data for 15 seconds
    frames = []
    timestamps = []
    pcm_frames = []
    start_time = time.time()
    duration = 15.0
    
    frame_count = 0
    last_log_time = start_time
    
    try:
        while time.time() - start_time < duration:
            # Read video frame
            ts_frame, frame = video_stream.read()
            if frame is not None:
                frames.append(frame)
                ts_val = ts_frame if ts_frame is not None else time.time()
                timestamps.append(ts_val)
                visual_pipeline.update_with_frame(frame, ts_val)
                frame_count += 1
                
                # Log progress every 3 seconds
                if time.time() - last_log_time >= 3.0:
                    elapsed = time.time() - start_time
                    LOGGER.info(f"  Progress: {elapsed:.1f}s / {duration:.1f}s - {frame_count} frames processed")
                    last_log_time = time.time()
            
            # Read audio
            ts_audio, pcm16 = audio_stream.read()
            if pcm16 is not None:
                pcm_frames.append(pcm16)
            
            time.sleep(0.01)
    
    except KeyboardInterrupt:
        LOGGER.info("")
        LOGGER.info("Interrupted by user. Analyzing collected data...")
    
    finally:
        video_stream.stop()
        audio_stream.stop()
    
    LOGGER.info("")
    LOGGER.info("=" * 80)
    LOGGER.info("Data Collection Complete")
    LOGGER.info("=" * 80)
    LOGGER.info(f"Total frames collected: {len(frames)}")
    LOGGER.info(f"Total audio samples: {len(pcm_frames)}")
    LOGGER.info("")
    
    # Prepare audio features
    import io
    import wave
    import numpy as np
    
    wav_bytes = b""
    if pcm_frames:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_writer:
            wav_writer.setnchannels(audio_stream.channel)
            wav_writer.setsampwidth(2)
            wav_writer.setframerate(audio_stream.sampling_rate)
            wav_writer.writeframes(b"".join(pcm_frames))
        wav_bytes = buffer.getvalue()
    
    audio_feats = {}
    if wav_bytes:
        try:
            audio_feats = va.extract_audio_features_from_wav_bytes(wav_bytes)
            LOGGER.info("Audio Features:")
            LOGGER.info(f"  Loudness (RMS): {audio_feats.get('A_loudness_rms', 0):.4f}")
            LOGGER.info(f"  Speech ratio: {audio_feats.get('A_speech_ratio', 0):.2%}")
            LOGGER.info("")
        except Exception as e:
            LOGGER.warning(f"Audio feature extraction failed: {e}")
    
    # Get visual summary
    if timestamps:
        t0, t1 = timestamps[0], timestamps[-1]
    else:
        t0 = t1 = time.time()
    
    video_text, video_feats = visual_pipeline.summarize_window(t0, t1)
    
    LOGGER.info("=" * 80)
    LOGGER.info("Visual Analysis Results")
    LOGGER.info("=" * 80)
    LOGGER.info(f"Window summary: {video_text}")
    LOGGER.info("")
    
    # Display detailed visual features
    LOGGER.info("Detailed Visual Features:")
    LOGGER.info(f"  CLIP Scene (mode): {video_feats.get('scene_type_mode', 'unknown')}")
    LOGGER.info(f"  CLIP Confidence: {video_feats.get('scene_conf_mean', 0):.2%}")
    LOGGER.info(f"  Keyframes analyzed: {video_feats.get('keyframe_count', 0)}")
    LOGGER.info("")
    
    LOGGER.info("Object Detection Counts:")
    LOGGER.info(f"  🛏️  Bedroom objects (bed): {video_feats.get('bedroom_hits_total', 0)}")
    LOGGER.info(f"  🛋️  Living room objects (couch/sofa): {video_feats.get('living_room_hits_total', 0)}")
    LOGGER.info(f"  🍳 Kitchen objects (refrigerator/oven): {video_feats.get('kitchen_hits_total', 0)}")
    LOGGER.info(f"  🏠 General home objects: {video_feats.get('home_hits_total', 0)}")
    LOGGER.info("")
    
    LOGGER.info("Scene Characteristics:")
    LOGGER.info(f"  Average people: {video_feats.get('person_count_mean', 0):.1f}")
    LOGGER.info(f"  Social density: {video_feats.get('social_density_mean', 0):.2f}")
    LOGGER.info(f"  Screen dominance: {video_feats.get('screen_dominance_mean', 0):.2%}")
    LOGGER.info(f"  Motion intensity: {video_feats.get('motion_intensity_mean', 0):.1f}")
    LOGGER.info(f"  Indoor/Outdoor score: {video_feats.get('io_score_mean', 0):.2f} (negative=indoor)")
    LOGGER.info("")
    
    # Apply causal reasoning
    LOGGER.info("=" * 80)
    LOGGER.info("Causal Scene Reasoning")
    LOGGER.info("=" * 80)
    
    causal_result = causal_reasoner.predict_with_explanations(video_feats, audio_feats)
    
    predicted_scene = causal_result.get("scene", "unknown")
    confidence = causal_result.get("prob", 0.0)
    
    LOGGER.info(f"🎯 Predicted Scene: {predicted_scene.upper()}")
    LOGGER.info(f"   Confidence: {confidence:.1%}")
    LOGGER.info("")
    
    # Show all scene scores
    all_scores = causal_result.get("all_scores", {})
    if all_scores:
        LOGGER.info("All Scene Probabilities:")
        sorted_scenes = sorted(all_scores.items(), key=lambda x: x[1]["prob"], reverse=True)
        for scene_name, scene_data in sorted_scenes:
            prob = scene_data["prob"]
            marker = "👉" if scene_name == predicted_scene else "  "
            LOGGER.info(f"  {marker} {scene_name:20s}: {prob:6.1%}")
        LOGGER.info("")
    
    # Show top contributing features
    top_causes = causal_result.get("top_causes", [])
    if top_causes:
        LOGGER.info("Top Contributing Features:")
        for i, cause in enumerate(top_causes, 1):
            feat_name = cause.get("feature", "unknown")
            description = cause.get("description", feat_name)
            delta = cause.get("delta", 0.0)
            value = cause.get("value", 0.0)
            LOGGER.info(f"  {i}. {description}")
            LOGGER.info(f"     Feature: {feat_name}, Value: {value:.2f}, Contribution: +{delta:.2f}")
        LOGGER.info("")
    
    # Show counterfactuals
    counterfactuals = causal_result.get("counterfactuals", [])
    if counterfactuals:
        LOGGER.info("Counterfactual Analysis (What if we remove each feature?):")
        for cf in counterfactuals:
            feat_name = cf.get("feature", "unknown")
            description = cf.get("description", feat_name)
            prob_after = cf.get("prob_after", 0.0)
            delta = cf.get("delta", 0.0)
            LOGGER.info(f"  Without '{description}': {prob_after:.1%} (change: {delta:+.1%})")
        LOGGER.info("")
    
    LOGGER.info("=" * 80)
    LOGGER.info("Test Complete!")
    LOGGER.info("=" * 80)
    LOGGER.info("")
    LOGGER.info("Summary:")
    LOGGER.info(f"  ✅ CLIP detected: {video_feats.get('scene_type_mode', 'unknown')}")
    LOGGER.info(f"  ✅ Causal reasoning predicted: {predicted_scene}")
    LOGGER.info(f"  ✅ Confidence: {confidence:.1%}")
    LOGGER.info("")
    
    # Provide recommendations
    if confidence < 0.5:
        LOGGER.info("⚠️  Low confidence! Recommendations:")
        LOGGER.info("  - Make sure room-specific objects are clearly visible")
        LOGGER.info("  - For bedroom: Show the bed")
        LOGGER.info("  - For living room: Show the couch/sofa")
        LOGGER.info("  - For kitchen: Show refrigerator or oven")
        LOGGER.info("  - Ensure good lighting")
        LOGGER.info("")
    
    if video_feats.get('bedroom_hits_total', 0) == 0 and \
       video_feats.get('living_room_hits_total', 0) == 0 and \
       video_feats.get('kitchen_hits_total', 0) == 0:
        LOGGER.info("⚠️  No room-specific objects detected!")
        LOGGER.info("  YOLOv12s may not have detected key furniture/appliances.")
        LOGGER.info("  Try adjusting camera angle or distance.")
        LOGGER.info("")


if __name__ == "__main__":
    main()

