"""Shared schema for optional DeepFace emotion features."""

from __future__ import annotations


EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
DEEPFACE_NUMERIC_FEATURES = [
    "deepface_face_detected_rate",
    "deepface_frames_analyzed",
    "deepface_dominant_consistency",
    *[f"deepface_{label}" for label in EMOTION_LABELS],
]
