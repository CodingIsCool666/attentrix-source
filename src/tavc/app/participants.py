"""Local automatic participant grouping for classroom app sessions."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from tavc.utils.opencv import prepare_opencv


UNKNOWN_PARTICIPANT_ID = "unknown"
DEFAULT_IDENTITY_MODEL_DIR = Path("data_processed/face_identity_models")
DEFAULT_YUNET_MODEL = DEFAULT_IDENTITY_MODEL_DIR / "face_detection_yunet_2023mar.onnx"
DEFAULT_SFACE_MODEL = DEFAULT_IDENTITY_MODEL_DIR / "face_recognition_sface_2021dec.onnx"


@dataclass(frozen=True)
class ParticipantSignatureResult:
    """Face-signature extraction result for one recording."""

    signature: list[float]
    metadata: dict[str, object]


class ParticipantRegistry:
    """Persist local face-signature clusters and assign friendly participant ids."""

    def __init__(
        self,
        path: str | Path,
        match_threshold: float = 0.75,
        min_detection_rate: float = 0.15,
    ) -> None:
        self.path = Path(path)
        self.match_threshold = float(match_threshold)
        self.min_detection_rate = float(min_detection_rate)

    def assign(
        self,
        signature: Sequence[float],
        session_id: str,
        metadata: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """Assign a recording signature to an existing or new auto participant."""
        meta = dict(metadata or {})
        detection_rate = _safe_float(meta.get("face_detection_rate", meta.get("detection_rate", 0.0)))
        vector = _normalize(signature)
        if not vector or detection_rate < self.min_detection_rate:
            return {
                "auto_participant_id": UNKNOWN_PARTICIPANT_ID,
                "match_status": "insufficient_face_signal",
                "match_similarity": 0.0,
                "match_threshold": self.match_threshold,
                "method": "largest_face_signature_v1",
                **meta,
            }

        registry = self._load()
        participants = registry.setdefault("participants", [])
        best_index = -1
        best_similarity = -1.0
        for index, participant in enumerate(participants):
            centroid = participant.get("signature_centroid", [])
            similarity = cosine_similarity(vector, centroid if isinstance(centroid, list) else [])
            if similarity > best_similarity:
                best_similarity = similarity
                best_index = index

        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if best_index >= 0 and best_similarity >= self.match_threshold:
            participant = participants[best_index]
            count = int(participant.get("session_count", 0))
            centroid = _normalize(participant.get("signature_centroid", []))
            updated = _normalize([(centroid[i] * count + vector[i]) / (count + 1) for i in range(len(vector))])
            participant["signature_centroid"] = updated
            participant["session_count"] = count + 1
            participant["updated_at"] = now
            sessions = list(participant.get("session_ids", []))
            if session_id not in sessions:
                sessions.append(session_id)
            participant["session_ids"] = sessions
            status = "matched_existing"
        else:
            participant = {
                "auto_participant_id": _next_participant_id(participants),
                "signature_centroid": vector,
                "session_count": 1,
                "created_at": now,
                "updated_at": now,
                "session_ids": [session_id],
            }
            participants.append(participant)
            status = "created_new"
            best_similarity = max(best_similarity, 0.0)

        registry["updated_at"] = now
        registry["match_threshold"] = self.match_threshold
        registry["min_detection_rate"] = self.min_detection_rate
        self._save(registry)
        return {
            "auto_participant_id": str(participant["auto_participant_id"]),
            "match_status": status,
            "match_similarity": round(float(best_similarity), 6),
            "match_threshold": self.match_threshold,
            "method": "largest_face_signature_v1",
            **meta,
        }

    def _load(self) -> dict[str, object]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return {"version": 1, "participants": []}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"version": 1, "participants": []}
        data.setdefault("version", 1)
        data.setdefault("participants", [])
        return data

    def _save(self, data: Mapping[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def extract_participant_signature(
    video_path: str | Path,
    sample_frames: int = 16,
    crop_size: int = 32,
) -> ParticipantSignatureResult:
    """Extract a compact, local face signature from the largest visible face."""
    sface_result = _extract_sface_signature(video_path, sample_frames=sample_frames)
    if sface_result.signature:
        return sface_result
    try:
        import cv2
        import numpy as np
    except Exception as exc:  # pragma: no cover - depends on optional runtime deps.
        return ParticipantSignatureResult(
            signature=[],
            metadata={
                "face_signature_status": "failed",
                "face_signature_reason": f"OpenCV unavailable: {exc}",
                "face_detection_rate": 0.0,
                "face_frames_used": 0,
                "face_frames_sampled": 0,
            },
        )
    prepare_opencv(cv2)

    video = Path(video_path)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        return ParticipantSignatureResult(
            signature=[],
            metadata={
                "face_signature_status": "failed",
                "face_signature_reason": f"could not open video: {video}",
                "face_detection_rate": 0.0,
                "face_frames_used": 0,
                "face_frames_sampled": 0,
            },
        )

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    indices = _sample_indices(frame_count, sample_frames)
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    crops = []
    sampled = 0
    face_count_total = 0
    try:
        for index in indices:
            if frame_count > 0:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                continue
            sampled += 1
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = [] if cascade.empty() else cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(32, 32))
            except cv2.error:
                continue
            face_count_total += len(faces)
            if len(faces) == 0:
                continue
            x, y, width, height = max(faces, key=lambda item: int(item[2]) * int(item[3]))
            crop = _crop_with_margin(gray, int(x), int(y), int(width), int(height), margin=0.24)
            try:
                crop = cv2.equalizeHist(crop)
                crop = cv2.resize(crop, (int(crop_size), int(crop_size)), interpolation=cv2.INTER_AREA)
            except cv2.error:
                continue
            vector = crop.astype("float32") / 255.0
            vector -= float(vector.mean())
            norm = float(np.linalg.norm(vector))
            if norm > 1e-8:
                crops.append((vector / norm).reshape(-1))
    finally:
        capture.release()

    if not crops:
        return ParticipantSignatureResult(
            signature=[],
            metadata={
                "face_signature_status": "no_face",
                "face_signature_reason": "no frontal face crop detected",
                "face_detection_rate": 0.0,
                "face_frames_used": 0,
                "face_frames_sampled": sampled,
                "face_average_count": round(face_count_total / sampled, 6) if sampled else 0.0,
            },
        )

    signature = np.mean(np.stack(crops, axis=0), axis=0)
    signature = signature / max(float(np.linalg.norm(signature)), 1e-8)
    detection_rate = len(crops) / sampled if sampled else 0.0
    return ParticipantSignatureResult(
        signature=[round(float(value), 8) for value in signature.tolist()],
        metadata={
            "face_signature_status": "ok",
            "face_signature_reason": "",
            "face_signature_backend": "opencv_haar_crop",
            "face_detection_rate": round(float(detection_rate), 6),
            "face_frames_used": len(crops),
            "face_frames_sampled": sampled,
            "face_average_count": round(face_count_total / sampled, 6) if sampled else 0.0,
            "face_signature_size": int(crop_size),
        },
    )


def _extract_sface_signature(
    video_path: str | Path,
    sample_frames: int = 16,
    detector_model: str | Path = DEFAULT_YUNET_MODEL,
    recognizer_model: str | Path = DEFAULT_SFACE_MODEL,
) -> ParticipantSignatureResult:
    """Extract a participant signature with OpenCV Zoo YuNet + SFace when available."""
    detector_path = Path(detector_model)
    recognizer_path = Path(recognizer_model)
    if not detector_path.exists() or not recognizer_path.exists():
        return ParticipantSignatureResult(signature=[], metadata={})
    try:
        import cv2
        import numpy as np
    except Exception as exc:  # pragma: no cover - depends on optional runtime deps.
        return ParticipantSignatureResult(
            signature=[],
            metadata={
                "face_signature_status": "failed",
                "face_signature_reason": f"OpenCV unavailable: {exc}",
                "face_signature_backend": "opencv_sface",
                "face_detection_rate": 0.0,
                "face_frames_used": 0,
                "face_frames_sampled": 0,
            },
        )
    prepare_opencv(cv2)
    if not hasattr(cv2, "FaceDetectorYN_create") or not hasattr(cv2, "FaceRecognizerSF_create"):
        return ParticipantSignatureResult(signature=[], metadata={})

    video = Path(video_path)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        return ParticipantSignatureResult(signature=[], metadata={})
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        indices = _sample_indices(frame_count, sample_frames)
        detector = cv2.FaceDetectorYN_create(str(detector_path), "", (320, 320), score_threshold=0.55, nms_threshold=0.3, top_k=5000)
        recognizer = cv2.FaceRecognizerSF_create(str(recognizer_path), "")
        features = []
        sampled = 0
        face_count_total = 0
        for index in indices:
            if frame_count > 0:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                continue
            sampled += 1
            try:
                height, width = frame.shape[:2]
                detector.setInputSize((int(width), int(height)))
                _, faces = detector.detect(frame)
            except cv2.error:
                continue
            if faces is None or len(faces) == 0:
                continue
            face_count_total += len(faces)
            face = max(faces, key=lambda item: float(item[2]) * float(item[3]))
            try:
                aligned = recognizer.alignCrop(frame, face)
                feature = recognizer.feature(aligned).reshape(-1).astype("float32")
            except cv2.error:
                continue
            norm = float(np.linalg.norm(feature))
            if norm > 1e-8:
                features.append(feature / norm)
    except Exception as exc:
        return ParticipantSignatureResult(
            signature=[],
            metadata={
                "face_signature_status": "failed",
                "face_signature_reason": f"SFace extraction failed: {exc}",
                "face_signature_backend": "opencv_sface",
                "face_detection_rate": 0.0,
                "face_frames_used": 0,
                "face_frames_sampled": 0,
            },
        )
    finally:
        capture.release()

    if not features:
        return ParticipantSignatureResult(
            signature=[],
            metadata={
                "face_signature_status": "no_face",
                "face_signature_reason": "no SFace face crop detected",
                "face_signature_backend": "opencv_sface",
                "face_detection_rate": 0.0,
                "face_frames_used": 0,
                "face_frames_sampled": sampled,
                "face_average_count": round(face_count_total / sampled, 6) if sampled else 0.0,
            },
        )
    signature = np.mean(np.stack(features, axis=0), axis=0)
    signature = signature / max(float(np.linalg.norm(signature)), 1e-8)
    detection_rate = len(features) / sampled if sampled else 0.0
    return ParticipantSignatureResult(
        signature=[round(float(value), 8) for value in signature.tolist()],
        metadata={
            "face_signature_status": "ok",
            "face_signature_reason": "",
            "face_signature_backend": "opencv_sface",
            "face_detection_rate": round(float(detection_rate), 6),
            "face_frames_used": len(features),
            "face_frames_sampled": sampled,
            "face_average_count": round(face_count_total / sampled, 6) if sampled else 0.0,
            "face_signature_size": int(signature.shape[0]),
        },
    )


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity for two numeric vectors."""
    if not left or not right or len(left) != len(right):
        return 0.0
    left_norm = math.sqrt(sum(float(value) * float(value) for value in left))
    right_norm = math.sqrt(sum(float(value) * float(value) for value in right))
    if left_norm <= 1e-12 or right_norm <= 1e-12:
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    return float(dot / (left_norm * right_norm))


def _crop_with_margin(gray, x: int, y: int, width: int, height: int, margin: float):
    pad_x = int(round(width * margin))
    pad_y = int(round(height * margin))
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(gray.shape[1], x + width + pad_x)
    bottom = min(gray.shape[0], y + height + pad_y)
    return gray[top:bottom, left:right]


def _normalize(values: Sequence[float] | object) -> list[float]:
    if not isinstance(values, Sequence):
        return []
    vector = [float(value) for value in values]
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 1e-12:
        return []
    return [float(value / norm) for value in vector]


def _next_participant_id(participants: Sequence[Mapping[str, object]]) -> str:
    used = []
    for participant in participants:
        value = str(participant.get("auto_participant_id", ""))
        if value.startswith("P") and value[1:].isdigit():
            used.append(int(value[1:]))
    return f"P{(max(used) if used else 0) + 1:03d}"


def _sample_indices(frame_count: int, sample_frames: int) -> list[int]:
    count = max(int(sample_frames), 1)
    if frame_count <= 0:
        return list(range(count))
    if frame_count <= count:
        return list(range(frame_count))
    return [round(index * (frame_count - 1) / max(count - 1, 1)) for index in range(count)]


def _safe_float(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0
