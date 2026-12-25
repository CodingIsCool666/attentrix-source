"""Raw-video audience feedback adapter for the CMOSE prototype model."""

from __future__ import annotations

import csv
import json
import math
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from tavc.evaluation.calibration import temperature_scale_probabilities
from tavc.evaluation.cmose_feedback import prediction_feedback_summary
from tavc.evaluation.confidence_policy import (
    POLICY_NO_SIGNAL,
    POLICY_OBSERVE,
    POLICY_SHOW,
    ConfidencePolicy,
    apply_confidence_policy,
)
from tavc.features.cmose_openface import OPENFACE_SEQUENCE_COLUMNS
from tavc.models.cmose_temporal import build_temporal_openface_model, candidate_from_mapping
from tavc.prototype.classroom_calibrator import (
    DEFAULT_CALIBRATOR_PATH,
    load_calibrator,
    predict_calibrated_row,
    predict_calibrated_rows,
)
from tavc.prototype.audience_tracking import AudienceMemberTracker, FaceObservation, track_face_observations
from tavc.signalroom.runtime_assets import FACE_LANDMARKER_PATH, HAND_LANDMARKER_PATH, YUNET_PATH
from tavc.utils.opencv import prepare_opencv


DEFAULT_CHECKPOINT = "results/cmose_temporal_openface/cmose_temporal_openface_model.pt"
DEFAULT_CALIBRATION_JSON = "results/cmose_temporal_openface_temperature_calibration/cmose_temperature_calibration.json"
DEFAULT_POLICY_JSON = "results/cmose_readiness_checkpoint_safe/cmose_readiness_checkpoint.json"
DEFAULT_LANDMARKER_MODEL = str(FACE_LANDMARKER_PATH)
DEFAULT_HAND_LANDMARKER_MODEL = str(HAND_LANDMARKER_PATH)
DEFAULT_YUNET_MODEL = str(YUNET_PATH)

ROOM_STATE_SCORES = {
    "low_re_engage": 0.0,
    "confused": 2.0,
    "engaged": 2.0,
    "highly_engaged": 3.0,
}
ROOM_AGGREGATION_METHOD = "equal_weight_individual_state_mean_v1"


@dataclass(frozen=True)
class VideoWindow:
    """One analysis window in seconds."""

    index: int
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class RuntimeSafetyConfig:
    """Quality gates for product-facing feedback."""

    min_detection_rate: float = 0.35
    min_average_faces: float = 0.35
    min_current_faces: float = 0.0
    min_brightness: float = 0.04
    min_sharpness: float = 0.002


@dataclass(frozen=True)
class RuntimeBehaviorConfig:
    """Behavior override settings for blank/confused low-engagement cues."""

    mode: str = "balanced"
    blank_low_probability: float = 0.36
    relaxed_blank_low_probability: float = 0.32
    temporal_min_consecutive: int = 1
    live_min_consecutive: int = 2


@dataclass(frozen=True)
class PreparedAudienceFrame:
    """One immutable detector result cached for an overlapping live window."""

    source: object
    rgb: object
    brightness: float
    sharpness: float
    observations: tuple[FaceObservation, ...]


BEHAVIOR_POLICY_CONFIGS = {
    "conservative": RuntimeBehaviorConfig(
        mode="conservative",
        blank_low_probability=0.42,
        relaxed_blank_low_probability=0.42,
        temporal_min_consecutive=3,
        live_min_consecutive=3,
    ),
    "balanced": RuntimeBehaviorConfig(
        mode="balanced",
        blank_low_probability=0.36,
        relaxed_blank_low_probability=0.36,
        temporal_min_consecutive=1,
        live_min_consecutive=2,
    ),
    "sensitive": RuntimeBehaviorConfig(
        mode="sensitive",
        blank_low_probability=0.32,
        relaxed_blank_low_probability=0.28,
        temporal_min_consecutive=1,
        live_min_consecutive=1,
    ),
}


def runtime_behavior_config(mode: str | None = "balanced") -> RuntimeBehaviorConfig:
    """Return product behavior policy settings."""
    key = str(mode or "balanced").strip().lower()
    if key not in BEHAVIOR_POLICY_CONFIGS:
        raise ValueError("behavior_policy must be one of: conservative, balanced, sensitive.")
    return BEHAVIOR_POLICY_CONFIGS[key]


def sample_video_windows(duration_seconds: float, window_seconds: float, stride_seconds: float) -> list[VideoWindow]:
    """Return deterministic analysis windows for a video duration."""
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive.")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive.")
    if stride_seconds <= 0:
        raise ValueError("stride_seconds must be positive.")
    if duration_seconds <= window_seconds:
        return [VideoWindow(0, 0.0, float(duration_seconds))]
    windows: list[VideoWindow] = []
    start = 0.0
    index = 0
    while start < duration_seconds:
        end = min(start + window_seconds, duration_seconds)
        if end - start >= min(1.0, window_seconds * 0.5):
            windows.append(VideoWindow(index, round(start, 4), round(end, 4)))
            index += 1
        if end >= duration_seconds:
            break
        start += stride_seconds
    return windows


def load_temperature(calibration_json: str | Path | None = DEFAULT_CALIBRATION_JSON, temperature: float | None = None) -> float | None:
    """Load a temperature value from calibration metadata."""
    if temperature is not None:
        return float(temperature)
    if not calibration_json:
        return None
    path = Path(calibration_json)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["temperature"])


def load_confidence_policy(policy_json: str | Path | None = DEFAULT_POLICY_JSON) -> ConfidencePolicy:
    """Load the safe confidence policy, falling back to conservative defaults."""
    if policy_json and Path(policy_json).exists():
        data = json.loads(Path(policy_json).read_text(encoding="utf-8"))
        return ConfidencePolicy(**dict(data["selected_policy"]))
    return ConfidencePolicy(
        show_threshold=0.93,
        observe_threshold=0.55,
        state_thresholds={"low_re_engage": 0.91, "engaged": 0.85, "highly_engaged": 0.93},
    )


def openface_like_row_from_box(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
    confidence: float = 1.0,
    columns: Sequence[str] = OPENFACE_SEQUENCE_COLUMNS,
    infer_rotation_from_position: bool = True,
) -> dict[str, float]:
    """Build an OpenFace-like row from a face box when landmarks are unavailable."""
    left, top, right, bottom = box
    box_width = max(float(right) - float(left), 1.0)
    box_height = max(float(bottom) - float(top), 1.0)
    center_x = (float(left) + float(right)) / (2.0 * max(float(width), 1.0))
    center_y = (float(top) + float(bottom)) / (2.0 * max(float(height), 1.0))
    area = (box_width * box_height) / max(float(width * height), 1.0)
    gaze_x = center_x - 0.5 if infer_rotation_from_position else 0.0
    gaze_y = center_y - 0.5 if infer_rotation_from_position else 0.0
    row = {column: 0.0 for column in columns}
    row.update(
        {
            "confidence": float(confidence),
            "success": 1.0,
            "gaze_0_x": gaze_x,
            "gaze_0_y": gaze_y,
            "gaze_0_z": 1.0,
            "gaze_1_x": gaze_x,
            "gaze_1_y": gaze_y,
            "gaze_1_z": 1.0,
            "gaze_angle_x": gaze_x,
            "gaze_angle_y": gaze_y,
            "pose_Tx": center_x - 0.5,
            "pose_Ty": center_y - 0.5,
            "pose_Tz": max(0.0, 1.0 - area),
            "pose_Rx": gaze_y,
            "pose_Ry": gaze_x,
            "pose_Rz": 0.0,
        }
    )
    return {column: float(row.get(column, 0.0)) for column in columns}


def aggregate_openface_rows(rows: Sequence[Mapping[str, float]], columns: Sequence[str] = OPENFACE_SEQUENCE_COLUMNS) -> dict[str, float]:
    """Average per-face rows into one audience-level row."""
    if not rows:
        return {column: 0.0 for column in columns}
    output: dict[str, float] = {}
    for column in columns:
        output[column] = float(sum(float(row.get(column, 0.0)) for row in rows) / len(rows))
    output["success"] = 1.0
    output["confidence"] = max(float(output.get("confidence", 0.0)), 0.5)
    return output


def apply_runtime_safety(
    row: Mapping[str, object],
    detection_rate: float,
    average_faces: float,
    brightness: float,
    sharpness: float,
    config: RuntimeSafetyConfig,
    current_faces: float | None = None,
) -> dict[str, object]:
    """Override product output when the raw-video signal is not reliable."""
    reasons = []
    if detection_rate < config.min_detection_rate:
        reasons.append(f"face detection rate {detection_rate:.2f} < {config.min_detection_rate:.2f}")
    if average_faces < config.min_average_faces:
        reasons.append(f"average faces {average_faces:.2f} < {config.min_average_faces:.2f}")
    if current_faces is not None and current_faces < config.min_current_faces:
        reasons.append(f"current faces {current_faces:.2f} < {config.min_current_faces:.2f}")
    if brightness < config.min_brightness:
        reasons.append(f"brightness {brightness:.2f} < {config.min_brightness:.2f}")
    if sharpness < config.min_sharpness:
        reasons.append(f"sharpness {sharpness:.3f} < {config.min_sharpness:.3f}")
    if not reasons:
        return dict(row, runtime_quality_status="ok", runtime_quality_reason="")
    return dict(
        row,
        policy_status=POLICY_NO_SIGNAL,
        policy_message="No reliable audience signal yet. Reposition the camera or observe another few seconds.",
        runtime_quality_status="blocked",
        runtime_quality_reason="; ".join(reasons),
    )


def _pose_evidence_is_reliable(row: Mapping[str, object]) -> bool:
    value = row.get("pose_evidence_reliable", True)
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def apply_behavior_signal_guards(row: Mapping[str, object]) -> dict[str, object]:
    """Guard presenter advice with observable face/expression cues."""
    output = dict(row)
    if output.get("policy_status") == POLICY_NO_SIGNAL:
        return output
    if output.get("feedback_3class") not in {"engaged", "highly_engaged"}:
        return output
    detection_rate = float(output.get("detection_rate", 0.0) or 0.0)
    average_faces = float(output.get("average_faces", 0.0) or 0.0)
    confusion_average_faces = average_faces if "average_faces" in output else detection_rate
    smile = float(output.get("heuristic_smile", 0.0) or 0.0)
    frown = float(output.get("heuristic_frown", 0.0) or 0.0)
    brow_down = float(output.get("heuristic_brow_down", 0.0) or 0.0)
    eye_squint = float(output.get("heuristic_eye_squint", 0.0) or 0.0)
    eye_closed = float(output.get("heuristic_eye_closed", 0.0) or 0.0)
    mouth_open = float(output.get("heuristic_mouth_open", 0.0) or 0.0)
    forwardness = float(output.get("heuristic_forwardness", 0.0) or 0.0)
    stability = float(output.get("heuristic_stability", 0.0) or 0.0)
    expression = float(output.get("heuristic_expression", 0.0) or 0.0)
    pose_motion = float(output.get("heuristic_pose_motion", 0.0) or 0.0)
    head_pitch = float(output.get("heuristic_head_pitch", 0.0) or 0.0)
    head_yaw = float(output.get("heuristic_head_yaw", 0.0) or 0.0)
    head_tilt = float(output.get("heuristic_head_tilt", 0.0) or 0.0)
    pose_reliable = _pose_evidence_is_reliable(output)
    posture_forwardness = forwardness if pose_reliable else 1.0
    posture_head_pitch = head_pitch if pose_reliable else 0.0
    posture_head_yaw = head_yaw if pose_reliable else 0.0
    posture_head_tilt = head_tilt if pose_reliable else 0.0
    neutral_attentive_visible = (
        detection_rate >= 0.75
        and average_faces >= 0.75
        and posture_forwardness >= 0.70
        and stability >= 0.70
        and pose_motion <= 0.055
        and frown < 0.03
        and brow_down < 0.08
        and eye_closed <= 0.58
        and mouth_open <= 0.55
    )
    confused_expression_visible = (
        brow_down >= 0.16
        or (brow_down >= 0.08 and (posture_forwardness <= 0.74 or stability <= 0.72 or pose_motion >= 0.04))
        or (eye_squint >= 0.20 and brow_down >= 0.05)
        or frown >= 0.12
        or (frown >= 0.055 and (posture_forwardness <= 0.72 or stability <= 0.68 or pose_motion >= 0.05))
        or (
            eye_squint >= 0.18
            and frown >= 0.008
            and pose_motion >= 0.018
            and mouth_open <= 0.26
            and posture_head_tilt <= 0.35
        )
        or (
            eye_squint >= 0.16
            and frown >= 0.018
            and 0.012 <= posture_head_tilt <= 0.35
            and mouth_open <= 0.30
        )
    )
    looking_away_visible = pose_reliable and (
        posture_forwardness <= 0.46
        or (posture_forwardness <= 0.54 and (stability <= 0.68 or pose_motion >= 0.04 or eye_closed >= 0.36))
        or (posture_forwardness <= 0.58 and (posture_head_yaw >= 0.30 or posture_head_pitch >= 0.30))
    )
    attentive_enough_for_confusion = (
        detection_rate >= 0.65
        and confusion_average_faces >= 0.55
        and posture_forwardness >= 0.60
        and stability >= 0.55
        and eye_closed <= 0.62
        and mouth_open <= 0.48
        and not looking_away_visible
    )
    sleepy_blank_visible = (
        eye_closed >= 0.65
        and mouth_open >= 0.14
        and (posture_forwardness <= 0.62 or stability <= 0.65 or pose_motion >= 0.05 or brow_down >= 0.06)
    )
    thinking_confused_visible = (
        eye_closed >= 0.25
        and mouth_open >= 0.16
        and posture_forwardness <= 0.70
        and stability <= 0.68
        and pose_motion >= 0.025
        and not neutral_attentive_visible
    )
    low_posture_visible = pose_reliable and posture_forwardness <= 0.45 and stability <= 0.55
    mouth_away_visible = pose_reliable and mouth_open >= 0.52 and posture_forwardness < 0.60
    clear_confusion_visible = (
        smile < 0.08
        and attentive_enough_for_confusion
        and not sleepy_blank_visible
        and (confused_expression_visible or thinking_confused_visible)
    )
    strong_low_visible = smile < 0.08 and (
        sleepy_blank_visible or low_posture_visible or mouth_away_visible or looking_away_visible
    )
    mild_concern_visible = (
        smile < 0.08
        and (
            frown >= 0.02
            or eye_closed >= 0.24
            or (posture_forwardness <= 0.60 and stability <= 0.50)
            or (mouth_open >= 0.48 and posture_forwardness < 0.65)
        )
    )
    if clear_confusion_visible:
        output.update(
            {
                "pred_engagement": "2",
                "pred_engagement_name": "engaged_confused",
                "feedback_3class": "confused",
                "feedback_binary": "continue",
                "feedback_action": "clarify",
                "presenter_message": "Audience looks engaged but confused. Clarify the point, slow down, or ask a check-for-understanding question.",
                "policy_status": POLICY_SHOW,
                "policy_message": "Audience looks engaged but confused. Clarify the point, slow down, or ask a check-for-understanding question.",
                "runtime_quality_status": "behavior_confusion",
                "runtime_quality_reason": "visible confusion cue from brow, squint, expression, or head motion",
            }
        )
        return output
    if strong_low_visible:
        output.update(
            {
                "pred_engagement": "1",
                "pred_engagement_name": "disengaged",
                "feedback_3class": "low_re_engage",
                "feedback_binary": "re_engage",
                "feedback_action": "re_engage",
                "presenter_message": "Audience attention looks low. Pause, ask a check-in question, or change pace.",
                "policy_status": POLICY_SHOW,
                "policy_message": "Audience attention looks low. Pause, ask a check-in question, or change pace.",
                "runtime_quality_status": "behavior_concern",
                "runtime_quality_reason": "visible low-attention cue from eye, gaze, mouth, or head stability",
            }
        )
        return output
    if mild_concern_visible and output.get("policy_status") == POLICY_SHOW and not neutral_attentive_visible:
        output.update(
            {
                "policy_status": POLICY_OBSERVE,
                "policy_message": "Some possible concern cues are visible, but they are not strong enough to call low engagement. Observe another moment.",
                "runtime_quality_status": "mild_behavior_concern",
                "runtime_quality_reason": "single weak concern cue from eye, mouth, expression, or head pose",
            }
        )
        return output
    positive_high_visible = (
        output.get("feedback_3class") == "highly_engaged"
        and smile >= 0.12
        and expression >= 0.35
        and posture_forwardness >= 0.50
        and stability >= 0.65
        and pose_motion <= 0.08
    )
    positive_engaged_visible = (
        output.get("feedback_3class") == "engaged"
        and smile >= 0.08
        and expression >= 0.25
        and posture_forwardness >= 0.62
        and stability >= 0.60
        and pose_motion <= 0.07
    )
    if output.get("policy_status") != POLICY_SHOW and not mild_concern_visible:
        if positive_high_visible or positive_engaged_visible:
            output.update(
                {
                    "policy_status": POLICY_SHOW,
                    "policy_message": str(output.get("presenter_message", "")),
                    "runtime_quality_status": "positive_evidence",
                    "runtime_quality_reason": "visible smile/expression and stable forward-facing posture",
                }
            )
            return output
        return output
    if output.get("policy_status") == POLICY_SHOW and neutral_attentive_visible:
        output.update(
            {
                "runtime_quality_status": "neutral_attentive",
                "runtime_quality_reason": "stable forward-facing attention without strong confusion cues",
            }
        )
        return output
    passive_visible = (
        detection_rate >= 0.75
        and posture_forwardness >= 0.75
        and stability >= 0.90
        and expression < 0.16
        and pose_motion < 0.02
    )
    if passive_visible:
        output.update(
            {
                "policy_status": POLICY_OBSERVE,
                "policy_message": "Audience is visible but too still or neutral to call engaged. Observe another moment before advising the speaker.",
                "runtime_quality_status": "passive_visible",
                "runtime_quality_reason": "face present with low expression and low motion",
            }
        )
        return output
    weak_positive_evidence = (
        (smile <= 0.0002 and (posture_forwardness <= 0.78 or mouth_open <= 0.24))
        or (smile <= 0.01 and pose_motion >= 0.036 and mouth_open <= 0.08)
        or (smile <= 0.001 and expression <= 0.26 and posture_forwardness >= 0.78)
    )
    if weak_positive_evidence:
        output.update(
            {
                "policy_status": POLICY_OBSERVE,
                "policy_message": "Audience is visible, but positive engagement evidence is weak. Observe another moment before advising the speaker.",
                "runtime_quality_status": "weak_positive_evidence",
                "runtime_quality_reason": "front-facing face without enough smile, expression, or active motion evidence",
            }
        )
        return output
    return output


def sustained_confusion_evidence(row: Mapping[str, object]) -> bool:
    """Return whether a row shows confusion cues rather than low-attention cues."""
    if row.get("policy_status") == POLICY_NO_SIGNAL:
        return False
    detection_rate = float(row.get("detection_rate", 0.0) or 0.0)
    average_faces = float(row.get("average_faces", 0.0) or 0.0)
    if detection_rate < 0.65 or average_faces < 0.65:
        return False
    smile = float(row.get("heuristic_smile", 0.0) or 0.0)
    frown = float(row.get("heuristic_frown", 0.0) or 0.0)
    brow_down = float(row.get("heuristic_brow_down", 0.0) or 0.0)
    eye_squint = float(row.get("heuristic_eye_squint", 0.0) or 0.0)
    eye_closed = float(row.get("heuristic_eye_closed", 0.0) or 0.0)
    mouth_open = float(row.get("heuristic_mouth_open", 0.0) or 0.0)
    forwardness = float(row.get("heuristic_forwardness", 0.0) or 0.0)
    stability = float(row.get("heuristic_stability", 0.0) or 0.0)
    pose_motion = float(row.get("heuristic_pose_motion", 0.0) or 0.0)
    head_pitch = float(row.get("heuristic_head_pitch", 0.0) or 0.0)
    head_yaw = float(row.get("heuristic_head_yaw", 0.0) or 0.0)
    head_tilt = float(row.get("heuristic_head_tilt", 0.0) or 0.0)
    pose_reliable = _pose_evidence_is_reliable(row)
    posture_forwardness = forwardness if pose_reliable else 1.0
    posture_head_tilt = head_tilt if pose_reliable else 0.0
    if smile > 0.08:
        return False
    looking_away_visible = pose_reliable and (
        posture_forwardness <= 0.46
        or (posture_forwardness <= 0.54 and (stability <= 0.68 or pose_motion >= 0.04 or eye_closed >= 0.36))
        or (posture_forwardness <= 0.58 and (head_yaw >= 0.30 or head_pitch >= 0.30))
    )
    attentive_enough_for_confusion = (
        posture_forwardness >= 0.60
        and stability >= 0.55
        and eye_closed <= 0.62
        and mouth_open <= 0.48
        and not looking_away_visible
    )
    if not attentive_enough_for_confusion:
        return False
    explicit_confusion = (
        brow_down >= 0.14
        or (brow_down >= 0.08 and (stability <= 0.78 or pose_motion >= 0.025 or posture_forwardness <= 0.74))
        or (eye_squint >= 0.20 and brow_down >= 0.05)
        or (frown >= 0.10 and (stability <= 0.80 or pose_motion >= 0.025 or posture_forwardness <= 0.70))
        or (
            eye_squint >= 0.18
            and frown >= 0.008
            and pose_motion >= 0.018
            and mouth_open <= 0.26
            and posture_head_tilt <= 0.35
        )
        or (
            eye_squint >= 0.16
            and frown >= 0.018
            and 0.012 <= posture_head_tilt <= 0.35
            and mouth_open <= 0.30
        )
    )
    confused_thinking = (
        eye_closed >= 0.24
        and mouth_open >= 0.16
        and posture_forwardness <= 0.70
        and stability <= 0.68
        and pose_motion >= 0.025
    )
    return bool(explicit_confusion or confused_thinking)


def sustained_low_evidence(row: Mapping[str, object], behavior_policy: str | RuntimeBehaviorConfig = "conservative") -> bool:
    """Return whether one window has repeatable blank/confused disengagement cues."""
    config = behavior_policy if isinstance(behavior_policy, RuntimeBehaviorConfig) else runtime_behavior_config(behavior_policy)
    if row.get("policy_status") == POLICY_NO_SIGNAL:
        return False
    if row.get("feedback_3class") not in {"engaged", "highly_engaged"}:
        return False
    detection_rate = float(row.get("detection_rate", 0.0) or 0.0)
    average_faces = float(row.get("average_faces", 0.0) or 0.0)
    smile = float(row.get("heuristic_smile", 0.0) or 0.0)
    frown = float(row.get("heuristic_frown", 0.0) or 0.0)
    brow_down = float(row.get("heuristic_brow_down", 0.0) or 0.0)
    eye_squint = float(row.get("heuristic_eye_squint", 0.0) or 0.0)
    eye_closed = float(row.get("heuristic_eye_closed", 0.0) or 0.0)
    mouth_open = float(row.get("heuristic_mouth_open", 0.0) or 0.0)
    forwardness = float(row.get("heuristic_forwardness", 0.0) or 0.0)
    stability = float(row.get("heuristic_stability", 0.0) or 0.0)
    expression = float(row.get("heuristic_expression", 0.0) or 0.0)
    pose_motion = float(row.get("heuristic_pose_motion", 0.0) or 0.0)
    head_tilt = float(row.get("heuristic_head_tilt", 0.0) or 0.0)
    visible = detection_rate >= 0.65 and average_faces >= 0.65
    if not visible or smile > 0.04:
        return False
    if not _pose_evidence_is_reliable(row):
        return sustained_confusion_evidence(row)
    explicit_confusion = (
        brow_down >= 0.14
        or (brow_down >= 0.08 and (stability <= 0.78 or pose_motion >= 0.025 or forwardness <= 0.74))
        or (eye_squint >= 0.20 and brow_down >= 0.05)
        or (frown >= 0.10 and (stability <= 0.80 or pose_motion >= 0.025 or forwardness <= 0.70))
        or (
            eye_squint >= 0.18
            and frown >= 0.008
            and pose_motion >= 0.018
            and mouth_open <= 0.26
            and head_tilt <= 0.35
        )
        or (
            eye_squint >= 0.16
            and frown >= 0.018
            and 0.012 <= head_tilt <= 0.35
            and mouth_open <= 0.30
        )
    )
    confused_thinking = (
        eye_closed >= 0.24
        and mouth_open >= 0.16
        and forwardness <= 0.70
        and stability <= 0.68
        and pose_motion >= 0.025
    )
    passive_flat_stare = (
        forwardness >= 0.72
        and stability >= 0.90
        and pose_motion <= 0.012
        and smile <= 0.003
        and mouth_open <= 0.18
        and eye_closed <= 0.22
        and expression <= 0.28
    )
    blank_frozen = (
        forwardness >= 0.60
        and stability >= 0.82
        and pose_motion <= 0.025
        and eye_closed >= 0.60
        and mouth_open >= 0.20
        and expression >= 0.55
        and (brow_down >= 0.06 or forwardness <= 0.68)
    )
    conservative_evidence = bool(confused_thinking or blank_frozen or explicit_confusion or passive_flat_stare)
    if config.mode == "conservative":
        return conservative_evidence
    calibrator_low_probability = float(row.get("calibrator_prob_low_re_engage", 0.0) or 0.0)
    low_probability_threshold = config.relaxed_blank_low_probability if config.mode == "sensitive" else config.blank_low_probability
    low_candidate_visible = calibrator_low_probability >= low_probability_threshold
    if not low_candidate_visible:
        return False
    passive_blank_candidate = (
        forwardness >= 0.70
        and stability >= 0.82
        and pose_motion <= 0.025
        and eye_closed >= 0.12
        and eye_squint >= 0.20
        and mouth_open <= 0.45
        and frown <= 0.04
    )
    confused_candidate = (
        brow_down >= 0.08
        or frown >= 0.05
        or (eye_squint >= 0.18 and frown >= 0.008 and mouth_open <= 0.30)
        or (
            eye_closed >= 0.24
            and mouth_open >= 0.16
            and stability <= 0.70
        )
    )
    if config.mode == "sensitive":
        relaxed_blank_candidate = (
            calibrator_low_probability >= config.relaxed_blank_low_probability
            and forwardness >= 0.68
            and stability >= 0.78
            and pose_motion <= 0.035
            and eye_closed >= 0.10
            and eye_squint >= 0.15
            and mouth_open <= 0.50
            and frown <= 0.05
        )
        return bool(conservative_evidence or passive_blank_candidate or confused_candidate or relaxed_blank_candidate)
    return bool(conservative_evidence or passive_blank_candidate or confused_candidate)


def apply_sustained_low_override(row: Mapping[str, object], behavior_policy: str | RuntimeBehaviorConfig = "balanced") -> dict[str, object]:
    """Convert a confirmed blank/confused window into presenter-facing low feedback."""
    config = behavior_policy if isinstance(behavior_policy, RuntimeBehaviorConfig) else runtime_behavior_config(behavior_policy)
    output = dict(row)
    if sustained_confusion_evidence(output):
        output.update(
            {
                "pred_engagement": "2",
                "pred_engagement_name": "engaged_confused",
                "feedback_3class": "confused",
                "feedback_binary": "continue",
                "feedback_action": "clarify",
                "presenter_message": "Sustained confusion cues are visible. Clarify the point or ask a quick check-for-understanding question.",
                "policy_status": POLICY_SHOW,
                "policy_message": "Sustained confusion cues are visible. Clarify the point or ask a quick check-for-understanding question.",
                "runtime_quality_status": "sustained_confusion",
                "runtime_quality_reason": f"{config.mode} policy: confusion cues cleared evidence threshold",
                "behavior_policy": config.mode,
            }
        )
        return output
    output.update(
        {
            "pred_engagement": "1",
            "pred_engagement_name": "disengaged",
            "feedback_3class": "low_re_engage",
            "feedback_binary": "re_engage",
            "feedback_action": "re_engage",
            "presenter_message": "Sustained blank or distracted attention cues are visible. Pause, re-engage, or change pace.",
            "policy_status": POLICY_SHOW,
            "policy_message": "Sustained blank or distracted attention cues are visible. Pause, re-engage, or change pace.",
            "runtime_quality_status": "sustained_blank_or_confused",
            "runtime_quality_reason": f"{config.mode} policy: blank or distracted cues cleared evidence threshold",
            "behavior_policy": config.mode,
        }
    )
    return output


def apply_temporal_behavior_guards(
    rows: Sequence[Mapping[str, object]],
    min_consecutive: int | None = None,
    behavior_policy: str | RuntimeBehaviorConfig = "balanced",
) -> list[dict[str, object]]:
    """Use adjacent windows to confirm blank/confused disengagement before showing low feedback."""
    config = behavior_policy if isinstance(behavior_policy, RuntimeBehaviorConfig) else runtime_behavior_config(behavior_policy)
    required = int(min_consecutive if min_consecutive is not None else config.temporal_min_consecutive)
    output = [dict(row) for row in rows]
    streak = 0
    for index, row in enumerate(output):
        if sustained_low_evidence(row, config):
            streak += 1
        else:
            streak = 0
        output[index]["behavior_policy"] = config.mode
        output[index]["low_evidence_streak"] = streak
        if streak >= required and row.get("feedback_3class") in {"engaged", "highly_engaged"}:
            output[index] = apply_sustained_low_override(row, config)
            output[index]["low_evidence_streak"] = streak
    return output


def heuristic_probabilities_from_sequence(
    sequence,
    columns: Sequence[str],
    metadata: Mapping[str, object],
) -> tuple[list[float], dict[str, float]]:
    """Estimate engagement probabilities from raw-video observable cues.

    This intentionally avoids pretending that MediaPipe-derived runtime features
    are identical to the CMOSE release's I3D/OpenFace/acoustic features. It is a
    conservative product scorer for live demos.
    """
    import numpy as np

    array = np.asarray(sequence, dtype="float32")

    def mean_abs(name: str) -> float:
        if name not in columns:
            return 0.0
        return float(np.mean(np.abs(array[:, columns.index(name)])))

    def mean_value(name: str) -> float:
        if name not in columns:
            return 0.0
        return float(np.mean(array[:, columns.index(name)]))

    def std_value(name: str) -> float:
        if name not in columns:
            return 0.0
        return float(np.std(array[:, columns.index(name)]))

    detection_rate = float(metadata.get("detection_rate", 0.0) or 0.0)
    brightness = float(metadata.get("brightness", 0.0) or 0.0)
    sharpness = float(metadata.get("sharpness", 0.0) or 0.0)
    gaze_deviation = mean_abs("gaze_angle_x") + mean_abs("gaze_angle_y")
    pose_motion = std_value("pose_Tx") + std_value("pose_Ty") + std_value("pose_Rx") + std_value("pose_Ry")
    head_pitch = mean_abs("pose_Rx")
    head_pitch_signed = mean_value("pose_Rx")
    head_yaw = mean_abs("pose_Ry")
    head_tilt = mean_abs("pose_Rz")
    head_tilt_signed = mean_value("pose_Rz")
    smile = mean_value("AU12_r")
    frown = mean_value("AU15_r")
    brow_down = mean_value("AU04_r")
    eye_squint = mean_value("AU07_r")
    blink_or_eye_closed = mean_value("AU45_r")
    mouth_open = mean_value("AU26_r")
    expression = _clamp(smile + frown + brow_down + eye_squint + mouth_open + blink_or_eye_closed, 0.0, 1.0)
    forwardness = _clamp(1.0 - 12.0 * gaze_deviation, 0.0, 1.0)
    stability = _clamp(1.0 - 10.0 * pose_motion, 0.0, 1.0)
    visual_quality = min(detection_rate, _clamp(brightness / 0.25, 0.0, 1.0), _clamp(sharpness / 0.05, 0.0, 1.0))
    score = (
        0.10
        + 0.32 * detection_rate
        + 0.25 * forwardness
        + 0.15 * stability
        + 0.12 * visual_quality
        + 0.20 * _clamp(smile, 0.0, 1.0)
        + 0.04 * _clamp(mouth_open, 0.0, 1.0)
        - 0.10 * _clamp(frown, 0.0, 1.0)
        - 0.10 * _clamp(brow_down, 0.0, 1.0)
        - 0.04 * _clamp(eye_squint, 0.0, 1.0)
        - 0.06 * _clamp(blink_or_eye_closed, 0.0, 1.0)
    )
    if smile < 0.12:
        score = min(score, 0.72)
    if detection_rate < 0.50:
        score = min(score, 0.45)
    score = _clamp(score, 0.0, 1.0)
    center = score * 3.0
    sigma = 0.38 + 0.22 * (1.0 - visual_quality)
    logits = [-(level - center) ** 2 / max(2.0 * sigma * sigma, 1e-6) for level in range(4)]
    max_logit = max(logits)
    exp_values = [math.exp(value - max_logit) for value in logits]
    total = sum(exp_values)
    probabilities = [value / total for value in exp_values]
    uniform_mix = 0.20 * (1.0 - visual_quality)
    probabilities = [(1.0 - uniform_mix) * value + uniform_mix * 0.25 for value in probabilities]
    norm = sum(probabilities)
    probabilities = [float(value / norm) for value in probabilities]
    diagnostics = {
        "heuristic_score": round(score, 6),
        "heuristic_forwardness": round(forwardness, 6),
        "heuristic_stability": round(stability, 6),
        "heuristic_visual_quality": round(visual_quality, 6),
        "heuristic_smile": round(smile, 6),
        "heuristic_frown": round(frown, 6),
        "heuristic_brow_down": round(brow_down, 6),
        "heuristic_eye_squint": round(eye_squint, 6),
        "heuristic_eye_closed": round(blink_or_eye_closed, 6),
        "heuristic_mouth_open": round(mouth_open, 6),
        "heuristic_expression": round(expression, 6),
        "heuristic_pose_motion": round(pose_motion, 6),
        "heuristic_head_pitch": round(head_pitch, 6),
        "heuristic_head_pitch_signed": round(head_pitch_signed, 6),
        "heuristic_head_yaw": round(head_yaw, 6),
        "heuristic_head_tilt": round(head_tilt, 6),
        "heuristic_head_tilt_signed": round(head_tilt_signed, 6),
    }
    return probabilities, diagnostics


def heuristic_prediction_from_sequence(
    sequence,
    columns: Sequence[str],
    metadata: Mapping[str, object],
    policy: ConfidencePolicy,
) -> dict[str, object]:
    """Return product feedback from the raw-video heuristic scorer."""
    probabilities, diagnostics = heuristic_probabilities_from_sequence(sequence, columns, metadata)
    feedback = prediction_feedback_summary(probabilities)
    row: dict[str, object] = {**feedback, **diagnostics, "scoring_mode": "heuristic"}
    for index, probability in enumerate(probabilities):
        row[f"prob_{index}"] = round(float(probability), 8)
    row["calibrated_confidence"] = round(float(feedback["confidence"]), 8)
    row.update(apply_confidence_policy(row, policy))
    return row


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


class AudienceVideoFeatureExtractor:
    """Extract OpenFace-like audience sequences from raw video frames."""

    def __init__(
        self,
        columns: Sequence[str] = OPENFACE_SEQUENCE_COLUMNS,
        landmarker_model: str | Path = DEFAULT_LANDMARKER_MODEL,
        hand_landmarker_model: str | Path = DEFAULT_HAND_LANDMARKER_MODEL,
        yunet_model: str | Path = DEFAULT_YUNET_MODEL,
        max_faces: int = 8,
        image_size: int = 512,
        preserve_aspect: bool = False,
        mirror_ensemble: bool = False,
        mirror_hand_ensemble: bool | None = None,
        mirror_ensemble_face_limit: int = 16,
        prepared_frame_cache_entries: int = 8,
        landmark_recovery_face_limit: int = 12,
        landmark_recovery_image_size: int = 256,
        landmark_recovery_max_face_area: float = 0.06,
        landmark_recovery_padding: float = 0.40,
    ) -> None:
        self.columns = list(columns)
        self.landmarker_model = Path(landmarker_model)
        self.hand_landmarker_model = Path(hand_landmarker_model)
        self.yunet_model = Path(yunet_model)
        self.max_faces = int(max_faces)
        self.image_size = int(image_size)
        self.preserve_aspect = bool(preserve_aspect)
        self.mirror_ensemble = bool(mirror_ensemble)
        self.mirror_hand_ensemble = (
            self.mirror_ensemble
            if mirror_hand_ensemble is None
            else bool(mirror_hand_ensemble)
        )
        self.mirror_ensemble_face_limit = max(int(mirror_ensemble_face_limit), 1)
        self.landmark_recovery_face_limit = max(int(landmark_recovery_face_limit), 0)
        self.landmark_recovery_image_size = max(int(landmark_recovery_image_size), 64)
        self.landmark_recovery_max_face_area = max(float(landmark_recovery_max_face_area), 0.0)
        self.landmark_recovery_padding = max(float(landmark_recovery_padding), 0.0)
        self._landmarker = None
        self._landmarker_error = ""
        self._hand_landmarker = None
        self._hand_landmarker_error = ""
        self._haar = None
        self._profile_haar = None
        self._yunet = None
        self._yunet_error = ""
        self._landmark_recovery_error = ""
        self._prepared_frame_cache_entries = max(int(prepared_frame_cache_entries), 1)
        self._prepared_frame_cache: OrderedDict[int, PreparedAudienceFrame] = OrderedDict()

    @property
    def backend(self) -> str:
        if self._landmarker is not None:
            return "mediapipe_face_landmarker"
        if self.landmarker_model.exists():
            return "mediapipe_face_landmarker_pending"
        if self.yunet_model.exists() and not self._yunet_error:
            return "opencv_yunet"
        return "opencv_haar"

    @property
    def prepared_frame_cache_size(self) -> int:
        """Return the number of overlapping source frames held in memory."""

        return len(self._prepared_frame_cache)

    def warm_up(self) -> bool:
        """Load the preferred detector before the first live camera sample."""
        ready = self._get_landmarker() is not None
        yunet_ready = self._get_yunet() is not None
        self._get_hand_landmarker()
        return ready or yunet_ready

    def close(self) -> None:
        """Release native MediaPipe resources owned by this extractor."""

        for attribute in ("_landmarker", "_hand_landmarker"):
            task = getattr(self, attribute, None)
            close = getattr(task, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
            setattr(self, attribute, None)
        self._yunet = None
        self._prepared_frame_cache.clear()

    def prepare_frame(self, frame: object) -> PreparedAudienceFrame:
        """Decode, resize, and analyze a source frame once across live windows."""

        cache_key = id(frame)
        cached = self._prepared_frame_cache.get(cache_key)
        if cached is not None and cached.source is frame:
            self._prepared_frame_cache.move_to_end(cache_key)
            return cached
        rgb = _pil_or_array_to_rgb_array(frame)
        rgb = _resize_rgb(rgb, self.image_size, preserve_aspect=self.preserve_aspect)
        quality = _frame_quality(rgb)
        prepared = PreparedAudienceFrame(
            source=frame,
            rgb=rgb,
            brightness=float(quality["brightness"]),
            sharpness=float(quality["sharpness"]),
            observations=tuple(self.frame_observations(rgb)),
        )
        self._prepared_frame_cache[cache_key] = prepared
        self._prepared_frame_cache.move_to_end(cache_key)
        while len(self._prepared_frame_cache) > self._prepared_frame_cache_entries:
            self._prepared_frame_cache.popitem(last=False)
        return prepared

    def _get_landmarker(self):
        if self._landmarker is not None or self._landmarker_error:
            return self._landmarker
        if not self.landmarker_model.exists() or self.landmarker_model.stat().st_size == 0:
            self._landmarker_error = f"missing landmarker model: {self.landmarker_model}"
            return None
        try:
            import mediapipe as mp

            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self.landmarker_model)),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_faces=self.max_faces,
                min_face_detection_confidence=0.25,
                min_face_presence_confidence=0.25,
                min_tracking_confidence=0.25,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            self._landmarker_error = str(exc)
            self._landmarker = None
        return self._landmarker

    def _get_hand_landmarker(self):
        if self._hand_landmarker is not None or self._hand_landmarker_error:
            return self._hand_landmarker
        if not self.hand_landmarker_model.exists() or self.hand_landmarker_model.stat().st_size == 0:
            self._hand_landmarker_error = f"missing hand landmarker model: {self.hand_landmarker_model}"
            return None
        try:
            import mediapipe as mp

            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self.hand_landmarker_model)),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_hands=max(1, min(self.max_faces, 8)),
                min_hand_detection_confidence=0.35,
                min_hand_presence_confidence=0.35,
                min_tracking_confidence=0.35,
            )
            self._hand_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            self._hand_landmarker_error = str(exc)
            self._hand_landmarker = None
        return self._hand_landmarker

    def _get_yunet(self):
        if self._yunet is not None or self._yunet_error:
            return self._yunet
        if not self.yunet_model.exists() or self.yunet_model.stat().st_size == 0:
            self._yunet_error = f"missing YuNet model: {self.yunet_model}"
            return None
        try:
            import cv2

            prepare_opencv(cv2)
            self._yunet = cv2.FaceDetectorYN.create(
                str(self.yunet_model),
                "",
                (320, 320),
                0.55,
                0.30,
                5000,
            )
        except Exception as exc:
            self._yunet_error = str(exc)
            self._yunet = None
        return self._yunet

    def frame_observations(self, rgb_frame) -> list[FaceObservation]:
        """Return feature rows and normalized boxes for every visible face."""
        landmarker = self._get_landmarker()
        primary: list[FaceObservation] = []
        if landmarker is not None:
            primary = self._landmarker_observations(rgb_frame, landmarker)
            if (
                self.mirror_ensemble
                and self.max_faces <= self.mirror_ensemble_face_limit
                and len(primary) <= self.mirror_ensemble_face_limit
            ):
                import numpy as np

                mirrored_frame = np.ascontiguousarray(np.asarray(rgb_frame)[:, ::-1])
                mirrored = self._landmarker_observations(mirrored_frame, landmarker)
                primary = _merge_mirrored_landmarker_observations(
                    primary,
                    mirrored,
                    max_faces=self.max_faces,
                )
        fallback = self._yunet_observations(rgb_frame) if len(primary) < self.max_faces else []
        recovered = self._recover_yunet_crop_landmarks(
            rgb_frame,
            landmarker,
            primary,
            fallback,
        )
        landmarks = _merge_face_observations(
            primary,
            recovered,
            max_faces=self.max_faces,
        )
        observations = _merge_face_observations(
            landmarks,
            fallback,
            max_faces=self.max_faces,
        )
        if observations:
            reliable_observations = _neutralize_unreliable_gallery_pose(
                observations,
                small_face_area=self.landmark_recovery_max_face_area,
            )
            return self._add_hand_context(rgb_frame, reliable_observations)
        haar = _neutralize_unreliable_gallery_pose(
            self._haar_observations(rgb_frame),
            small_face_area=self.landmark_recovery_max_face_area,
        )
        return self._add_hand_context(rgb_frame, haar)

    def _yunet_observations(self, rgb_frame) -> list[FaceObservation]:
        """Detect faces with YuNet when landmark estimation misses partial profiles."""

        detector = self._get_yunet()
        if detector is None:
            return []
        try:
            import cv2
            import numpy as np

            prepare_opencv(cv2)
            array = np.asarray(rgb_frame)
            height, width = array.shape[:2]
            detector.setInputSize((int(width), int(height)))
            bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
            _, faces = detector.detect(bgr)
        except Exception as exc:
            self._yunet_error = str(exc)
            self._yunet = None
            return []
        if faces is None:
            return []
        observations: list[FaceObservation] = []
        for detection in list(faces)[: self.max_faces]:
            values = [float(value) for value in detection]
            if len(values) < 15:
                continue
            x, y, box_width, box_height = values[:4]
            score = _clamp(values[14], 0.0, 1.0)
            right = x + max(box_width, 1.0)
            bottom = y + max(box_height, 1.0)
            features = openface_like_row_from_box(
                (x, y, right, bottom),
                width=width,
                height=height,
                confidence=score,
                columns=self.columns,
                infer_rotation_from_position=False,
            )
            eye_mid_x = (values[4] + values[6]) / 2.0
            relative_nose_offset = (values[8] - eye_mid_x) / max(box_width, 1.0)
            yaw = _clamp(relative_nose_offset * 0.60, -0.12, 0.12)
            for key in ("pose_Ry", "gaze_angle_x", "gaze_0_x", "gaze_1_x"):
                if key in features:
                    features[key] = yaw
            observations.append(
                FaceObservation(
                    features=features,
                    bbox=(
                        _clamp(x / max(width, 1), 0.0, 1.0),
                        _clamp(y / max(height, 1), 0.0, 1.0),
                        _clamp(right / max(width, 1), 0.0, 1.0),
                        _clamp(bottom / max(height, 1), 0.0, 1.0),
                    ),
                    source="opencv_yunet",
                )
            )
        return observations

    def _recover_yunet_crop_landmarks(
        self,
        rgb_frame,
        landmarker,
        primary: Sequence[FaceObservation],
        fallback: Sequence[FaceObservation],
    ) -> list[FaceObservation]:
        """Enlarge small YuNet faces so MediaPipe can recover expression evidence."""

        if landmarker is None or self.landmark_recovery_face_limit <= 0:
            return []
        candidates = [
            observation
            for observation in fallback
            if _normalized_box_area(observation.bbox) <= self.landmark_recovery_max_face_area
            and not any(
                _normalized_box_iou(observation.bbox, existing.bbox) >= 0.30
                for existing in primary
            )
        ]
        candidates.sort(key=lambda item: _normalized_box_area(item.bbox), reverse=True)
        distinct_candidates: list[FaceObservation] = []
        for observation in candidates:
            if any(
                _normalized_box_iou(observation.bbox, existing.bbox) >= 0.30
                for existing in distinct_candidates
            ):
                continue
            distinct_candidates.append(observation)
        recovered: list[FaceObservation] = []
        for observation in distinct_candidates[: self.landmark_recovery_face_limit]:
            crop = _padded_face_crop(
                rgb_frame,
                observation.bbox,
                padding=self.landmark_recovery_padding,
            )
            if crop is None:
                continue
            enlarged = _resize_rgb(
                crop,
                self.landmark_recovery_image_size,
                preserve_aspect=False,
            )
            try:
                crop_observations = self._landmarker_observations(enlarged, landmarker)
            except Exception as exc:
                self._landmark_recovery_error = str(exc)
                continue
            if not crop_observations:
                continue
            if (
                self.mirror_ensemble
                and self.max_faces <= self.mirror_ensemble_face_limit
            ):
                import numpy as np

                mirrored_crop = np.ascontiguousarray(np.asarray(enlarged)[:, ::-1])
                try:
                    mirrored_observations = self._landmarker_observations(
                        mirrored_crop,
                        landmarker,
                    )
                except Exception as exc:
                    self._landmark_recovery_error = str(exc)
                    mirrored_observations = []
                crop_observations = _merge_mirrored_landmarker_observations(
                    crop_observations,
                    mirrored_observations,
                    max_faces=1,
                )
            centered = min(
                crop_observations,
                key=lambda item: math.hypot(item.center[0] - 0.5, item.center[1] - 0.5),
            )
            # Keep crop-local pose out of the trained feature row. The product
            # can still use it as conservative, far-face-only screen-facing
            # evidence after the model has made its prediction.
            features = dict(observation.features)
            for name, value in centered.features.items():
                if str(name).startswith("AU"):
                    features[name] = float(value)
            for name in ("confidence", "success"):
                features[name] = max(
                    float(features.get(name, 0.0)),
                    float(centered.features.get(name, 0.0)),
                )
            if "pose_Rz" in centered.features:
                features["pose_Rz"] = float(centered.features["pose_Rz"])
            left, top, right, bottom = observation.bbox
            features.update(
                {
                    "pose_Tx": 0.5 * (float(left) + float(right)) - 0.5,
                    "pose_Ty": 0.5 * (float(top) + float(bottom)) - 0.5,
                    "pose_Tz": 1.0 - _normalized_box_area(observation.bbox),
                }
            )
            recovered.append(
                FaceObservation(
                    features=features,
                    bbox=observation.bbox,
                    source="mediapipe_face_landmarker_yunet_crop",
                    context={
                        **dict(centered.context),
                        "landmark_recovered_from_yunet": 1.0,
                        "pose_evidence_reliable": 0.0,
                        "crop_local_pose_available": 1.0,
                        "crop_local_pose_Rx": float(
                            centered.features.get("pose_Rx", 0.0) or 0.0
                        ),
                        "crop_local_pose_Ry": float(
                            centered.features.get("pose_Ry", 0.0) or 0.0
                        ),
                        "crop_local_gaze_angle_x": float(
                            centered.features.get("gaze_angle_x", 0.0) or 0.0
                        ),
                        "crop_local_gaze_angle_y": float(
                            centered.features.get("gaze_angle_y", 0.0) or 0.0
                        ),
                    },
                )
            )
        return recovered

    def _add_hand_context(
        self,
        rgb_frame,
        observations: Sequence[FaceObservation],
    ) -> list[FaceObservation]:
        if not observations:
            return []
        hand_landmarker = self._get_hand_landmarker()
        if hand_landmarker is None:
            return list(observations)
        try:
            import mediapipe as mp
            import numpy as np

            def detect_hands(frame) -> list[list[tuple[float, float]]]:
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(frame))
                result = hand_landmarker.detect(image)
                return [
                    [(float(point.x), float(point.y)) for point in landmarks]
                    for landmarks in list(getattr(result, "hand_landmarks", None) or [])
                ]

            hands = detect_hands(rgb_frame)
            if (
                self.mirror_hand_ensemble
                and self.max_faces <= self.mirror_ensemble_face_limit
                and len(observations) <= self.mirror_ensemble_face_limit
            ):
                mirrored_frame = np.ascontiguousarray(np.asarray(rgb_frame)[:, ::-1])
                mirrored_hands = detect_hands(mirrored_frame)
                aligned_hands = [
                    [(1.0 - float(x), float(y)) for x, y in hand]
                    for hand in mirrored_hands
                ]
                hands = [*hands, *aligned_hands]
        except Exception as exc:
            self._hand_landmarker_error = str(exc)
            return list(observations)
        return [
            FaceObservation(
                features=dict(observation.features),
                bbox=observation.bbox,
                source=observation.source,
                context={
                    **dict(observation.context),
                    **_hand_context_for_face(observation.bbox, hands),
                },
            )
            for observation in observations
        ]

    def frame_rows(self, rgb_frame) -> list[dict[str, float]]:
        """Return per-face OpenFace-like rows for legacy audience aggregation."""
        return [dict(observation.features) for observation in self.frame_observations(rgb_frame)]

    def _landmarker_observations(self, rgb_frame, landmarker) -> list[FaceObservation]:
        import mediapipe as mp
        import numpy as np

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(rgb_frame))
        result = landmarker.detect(image)
        landmarks_groups = list(getattr(result, "face_landmarks", None) or [])
        blendshape_groups = list(getattr(result, "face_blendshapes", None) or [])
        matrix_groups = list(getattr(result, "facial_transformation_matrixes", None) or [])
        observations = []
        for index, landmarks in enumerate(landmarks_groups[: self.max_faces]):
            row = {column: 0.0 for column in self.columns}
            xs = [float(point.x) for point in landmarks]
            ys = [float(point.y) for point in landmarks]
            zs = [float(point.z) for point in landmarks]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            center_x = (min_x + max_x) / 2.0
            center_y = (min_y + max_y) / 2.0
            nose = landmarks[1] if len(landmarks) > 1 else landmarks[0]
            gaze_x = float(nose.x) - center_x
            gaze_y = float(nose.y) - center_y
            row.update(
                {
                    "confidence": 1.0,
                    "success": 1.0,
                    "gaze_0_x": gaze_x,
                    "gaze_0_y": gaze_y,
                    "gaze_0_z": 1.0,
                    "gaze_1_x": gaze_x,
                    "gaze_1_y": gaze_y,
                    "gaze_1_z": 1.0,
                    "gaze_angle_x": gaze_x,
                    "gaze_angle_y": gaze_y,
                    "pose_Tx": center_x - 0.5,
                    "pose_Ty": center_y - 0.5,
                    "pose_Tz": 1.0 - max((max_x - min_x) * (max_y - min_y), 0.0),
                    "pose_Rx": float(nose.y) - center_y,
                    "pose_Ry": float(nose.x) - center_x,
                    "pose_Rz": _matrix_rotation_proxy(matrix_groups, index),
                }
            )
            row.update(_blendshape_to_openface_aus(blendshape_groups[index] if index < len(blendshape_groups) else []))
            bbox = (
                _clamp(min_x, 0.0, 1.0),
                _clamp(min_y, 0.0, 1.0),
                _clamp(max_x, 0.0, 1.0),
                _clamp(max_y, 0.0, 1.0),
            )
            observations.append(
                FaceObservation(
                    features={column: float(row.get(column, 0.0)) for column in self.columns},
                    bbox=bbox,
                    source="mediapipe_face_landmarker",
                )
            )
        return observations

    def _haar_observations(self, rgb_frame) -> list[FaceObservation]:
        import cv2
        import numpy as np

        prepare_opencv(cv2)
        if self._haar is None:
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(str(cascade_path))
        if self._profile_haar is None:
            profile_path = Path(cv2.data.haarcascades) / "haarcascade_profileface.xml"
            self._profile_haar = cv2.CascadeClassifier(str(profile_path))
        if self._haar.empty() and self._profile_haar.empty():
            return []
        try:
            gray = cv2.cvtColor(np.asarray(rgb_frame), cv2.COLOR_RGB2GRAY)
            frontal = [] if self._haar.empty() else self._haar.detectMultiScale(
                gray,
                scaleFactor=1.08,
                minNeighbors=4,
                minSize=(24, 24),
            )
            profile = []
            if not self._profile_haar.empty() and len(frontal) < self.max_faces:
                direct = self._profile_haar.detectMultiScale(
                    gray,
                    scaleFactor=1.08,
                    minNeighbors=4,
                    minSize=(24, 24),
                )
                flipped = self._profile_haar.detectMultiScale(
                    cv2.flip(gray, 1),
                    scaleFactor=1.08,
                    minNeighbors=4,
                    minSize=(24, 24),
                )
                profile = _profile_face_boxes(gray.shape[1], direct, flipped)
        except cv2.error:
            return []
        candidates = [(*map(int, box), 0) for box in frontal]
        for profile_box in profile:
            if any(_pixel_box_iou(profile_box[:4], candidate[:4]) >= 0.35 for candidate in candidates):
                continue
            candidates.append(profile_box)
        boxes = _consolidate_haar_face_fragments(candidates)
        boxes = sorted(boxes, key=lambda item: int(item[2]) * int(item[3]), reverse=True)[: self.max_faces]
        frame_width = max(float(rgb_frame.shape[1]), 1.0)
        frame_height = max(float(rgb_frame.shape[0]), 1.0)
        observations = []
        for x, y, width, height, profile_direction, lower_face_fragment in boxes:
            confidence = 0.58 if profile_direction else 0.72
            features = openface_like_row_from_box(
                (x, y, x + width, y + height),
                rgb_frame.shape[1],
                rgb_frame.shape[0],
                confidence=confidence,
                columns=self.columns,
                infer_rotation_from_position=False,
            )
            if not profile_direction:
                if "AU12_r" in features:
                    features["AU12_r"] = 0.20 if lower_face_fragment else 0.0
            if profile_direction:
                yaw = 0.08 * float(profile_direction)
                for key in ("pose_Ry", "gaze_angle_x", "gaze_0_x", "gaze_1_x"):
                    if key in features:
                        features[key] = yaw
            source = "opencv_frontal" if not profile_direction else (
                "opencv_profile_left" if profile_direction > 0 else "opencv_profile_right"
            )
            observations.append(
                FaceObservation(
                    features=features,
                    bbox=(
                        _clamp(float(x) / frame_width, 0.0, 1.0),
                        _clamp(float(y) / frame_height, 0.0, 1.0),
                        _clamp(float(x + width) / frame_width, 0.0, 1.0),
                        _clamp(float(y + height) / frame_height, 0.0, 1.0),
                    ),
                    source=source,
                )
            )
        return observations

    # Kept for callers that used the original private helpers in experiments.
    def _landmarker_rows(self, rgb_frame, landmarker) -> list[dict[str, float]]:
        return [dict(observation.features) for observation in self._landmarker_observations(rgb_frame, landmarker)]

    def _haar_rows(self, rgb_frame) -> list[dict[str, float]]:
        return [dict(observation.features) for observation in self._haar_observations(rgb_frame)]


def _merge_face_observations(
    primary: Sequence[FaceObservation],
    fallback: Sequence[FaceObservation],
    max_faces: int,
    duplicate_iou: float = 0.30,
) -> list[FaceObservation]:
    """Keep primary landmarks and add only non-overlapping fallback faces."""

    merged = list(primary[: max(int(max_faces), 0)])
    for observation in fallback:
        if len(merged) >= max(int(max_faces), 0):
            break
        if any(_normalized_box_iou(observation.bbox, existing.bbox) >= duplicate_iou for existing in merged):
            continue
        merged.append(observation)
    return merged


_MIRROR_SIGN_FEATURES = {
    "gaze_0_x",
    "gaze_1_x",
    "gaze_angle_x",
    "pose_Tx",
    "pose_Ry",
    "pose_Rz",
}


def _align_mirrored_observation(observation: FaceObservation) -> FaceObservation:
    """Map one mirrored-frame observation back into source-frame coordinates."""

    left, top, right, bottom = observation.bbox
    features = {
        name: (-float(value) if name in _MIRROR_SIGN_FEATURES else float(value))
        for name, value in observation.features.items()
    }
    return FaceObservation(
        features=features,
        bbox=(1.0 - float(right), float(top), 1.0 - float(left), float(bottom)),
        source="mediapipe_face_landmarker_mirror",
        context=dict(observation.context),
    )


def _average_face_observation_pair(
    original: FaceObservation,
    mirrored: FaceObservation,
) -> FaceObservation:
    """Average equivalent face evidence from both horizontal orientations."""

    feature_names = set(original.features) | set(mirrored.features)
    features = {
        name: 0.5
        * (
            float(original.features.get(name, 0.0))
            + float(mirrored.features.get(name, 0.0))
        )
        for name in feature_names
    }
    context_names = set(original.context) | set(mirrored.context)
    context = {
        name: 0.5
        * (
            float(original.context.get(name, 0.0))
            + float(mirrored.context.get(name, 0.0))
        )
        for name in context_names
    }
    bbox = tuple(
        0.5 * (float(first) + float(second))
        for first, second in zip(original.bbox, mirrored.bbox)
    )
    return FaceObservation(
        features=features,
        bbox=bbox,
        source="mediapipe_face_landmarker_mirror_ensemble",
        context=context,
    )


def _merge_mirrored_landmarker_observations(
    original: Sequence[FaceObservation],
    mirrored: Sequence[FaceObservation],
    max_faces: int,
    match_iou: float = 0.15,
) -> list[FaceObservation]:
    """Pair faces and average their left/right mirrored landmark evidence."""

    limit = max(int(max_faces), 0)
    aligned = [_align_mirrored_observation(item) for item in mirrored]
    if not original:
        return aligned[:limit]

    def geometry(first: FaceObservation, second: FaceObservation) -> tuple[float, float, float]:
        overlap = _normalized_box_iou(first.bbox, second.bbox)
        first_width = max(float(first.bbox[2]) - float(first.bbox[0]), 1e-6)
        first_height = max(float(first.bbox[3]) - float(first.bbox[1]), 1e-6)
        second_width = max(float(second.bbox[2]) - float(second.bbox[0]), 1e-6)
        second_height = max(float(second.bbox[3]) - float(second.bbox[1]), 1e-6)
        first_area = first_width * first_height
        second_area = second_width * second_height
        size_ratio = min(first_area, second_area) / max(first_area, second_area)
        first_center = first.center
        second_center = second.center
        center_distance = math.hypot(
            first_center[0] - second_center[0],
            first_center[1] - second_center[1],
        )
        box_scale = max(
            math.hypot(first_width, first_height),
            math.hypot(second_width, second_height),
        )
        return overlap, size_ratio, center_distance / max(box_scale, 1e-6)

    def possible_match(first: FaceObservation, second: FaceObservation) -> bool:
        overlap, size_ratio, relative_distance = geometry(first, second)
        return overlap >= match_iou or (size_ratio >= 0.50 and relative_distance <= 0.50)

    candidates = sorted(
        (
            (*geometry(first, second), first_index, second_index)
            for first_index, first in enumerate(original)
            for second_index, second in enumerate(aligned)
        ),
        key=lambda item: (item[0], item[1], -item[2]),
        reverse=True,
    )
    pairs: dict[int, int] = {}
    used_mirrored: set[int] = set()
    for overlap, size_ratio, relative_distance, first_index, second_index in candidates:
        nearby_same_scale = size_ratio >= 0.50 and relative_distance <= 0.50
        if (
            (overlap < match_iou and not nearby_same_scale)
            or first_index in pairs
            or second_index in used_mirrored
        ):
            continue
        pairs[first_index] = second_index
        used_mirrored.add(second_index)

    output = [
        _average_face_observation_pair(item, aligned[pairs[index]])
        if index in pairs
        else item
        for index, item in enumerate(original)
    ]
    for second_index, candidate in enumerate(aligned):
        if len(output) >= limit:
            break
        if second_index in used_mirrored:
            continue
        if any(possible_match(existing, candidate) for existing in original):
            continue
        if any(_normalized_box_iou(candidate.bbox, existing.bbox) >= match_iou for existing in output):
            continue
        output.append(candidate)
    return output[:limit]


def _normalized_box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(
        0.0,
        float(box[3]) - float(box[1]),
    )


_UNRELIABLE_GALLERY_POSE_FEATURES = {
    "gaze_0_x",
    "gaze_0_y",
    "gaze_1_x",
    "gaze_1_y",
    "gaze_angle_x",
    "gaze_angle_y",
    "pose_Rx",
    "pose_Ry",
}


def _neutralize_unreliable_gallery_pose(
    observations: Sequence[FaceObservation],
    small_face_area: float = 0.06,
) -> list[FaceObservation]:
    """Keep expression evidence and isolate uncertain small-gallery pose.

    Small full-frame MediaPipe faces and YuNet's keypoint-based profile yaw
    retain their original pose in context for a stricter product-only temporal
    check. The model-facing feature row stays neutralized, and crop-recovered
    or geometry-only fallback faces never expose raw pose.
    """

    output: list[FaceObservation] = []
    for observation in observations:
        crop_recovered = observation.source.endswith("_yunet_crop")
        small_gallery_face = (
            _normalized_box_area(observation.bbox) <= max(float(small_face_area), 0.0)
        )
        pose_reliable = not (crop_recovered or small_gallery_face)
        if pose_reliable:
            output.append(observation)
            continue
        features = dict(observation.features)
        context = dict(observation.context)
        raw_pose_available = bool(
            small_gallery_face
            and not crop_recovered
            and (
                observation.source.startswith("mediapipe_face_landmarker")
                or observation.source == "opencv_yunet"
            )
        )
        context["raw_gallery_pose_available"] = 1.0 if raw_pose_available else 0.0
        if raw_pose_available:
            for name in ("pose_Rx", "pose_Ry", "gaze_angle_x", "gaze_angle_y"):
                context[f"raw_gallery_{name}"] = float(features.get(name, 0.0) or 0.0)
        for name in _UNRELIABLE_GALLERY_POSE_FEATURES:
            features[name] = 0.0
        output.append(
            FaceObservation(
                features=features,
                bbox=observation.bbox,
                source=observation.source,
                context={
                    **context,
                    "pose_evidence_reliable": 0.0,
                },
            )
        )
    return output


def _padded_face_crop(
    rgb_frame,
    bbox: Sequence[float],
    padding: float,
):
    """Return a square source-frame crop centered on one normalized face box."""

    import numpy as np

    array = np.asarray(rgb_frame)
    if array.ndim < 2 or array.size == 0:
        return None
    height, width = array.shape[:2]
    face_width = max((float(bbox[2]) - float(bbox[0])) * width, 1.0)
    face_height = max((float(bbox[3]) - float(bbox[1])) * height, 1.0)
    center_x = 0.5 * (float(bbox[0]) + float(bbox[2])) * width
    center_y = 0.5 * (float(bbox[1]) + float(bbox[3])) * height
    target_side = max(
        8,
        int(
            math.ceil(
                max(face_width, face_height)
                * (1.0 + 2.0 * max(float(padding), 0.0))
            )
        ),
    )
    desired_left = int(math.floor(center_x - target_side / 2.0))
    desired_top = int(math.floor(center_y - target_side / 2.0))
    desired_right = desired_left + target_side
    desired_bottom = desired_top + target_side
    source_left = max(0, desired_left)
    source_top = max(0, desired_top)
    source_right = min(width, desired_right)
    source_bottom = min(height, desired_bottom)
    if source_right <= source_left or source_bottom <= source_top:
        return None
    crop = array[source_top:source_bottom, source_left:source_right]
    pad_width = [
        (max(0, -desired_top), max(0, desired_bottom - height)),
        (max(0, -desired_left), max(0, desired_right - width)),
        *([(0, 0)] * max(0, array.ndim - 2)),
    ]
    if any(before or after for before, after in pad_width):
        crop = np.pad(crop, pad_width, mode="edge")
    if crop.shape[0] != target_side or crop.shape[1] != target_side:
        return None
    return np.ascontiguousarray(crop)


def _normalized_box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    left = max(float(first[0]), float(second[0]))
    top = max(float(first[1]), float(second[1]))
    right = min(float(first[2]), float(second[2]))
    bottom = min(float(first[3]), float(second[3]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = _normalized_box_area(first)
    second_area = _normalized_box_area(second)
    union = first_area + second_area - intersection
    return float(intersection / union) if union > 0.0 else 0.0


def _profile_face_boxes(
    frame_width: int,
    direct: Sequence[Sequence[int]],
    flipped: Sequence[Sequence[int]],
) -> list[tuple[int, int, int, int, int]]:
    """Map both profile-cascade directions into source-frame coordinates."""

    candidates = [(*map(int, box), 1) for box in direct]
    candidates.extend(
        (
            int(frame_width) - int(x) - int(width),
            int(y),
            int(width),
            int(height),
            -1,
        )
        for x, y, width, height in flipped
    )
    output: list[tuple[int, int, int, int, int]] = []
    for candidate in candidates:
        if any(_pixel_box_iou(candidate[:4], existing[:4]) >= 0.45 for existing in output):
            continue
        output.append(candidate)
    return output


def _consolidate_haar_face_fragments(
    candidates: Sequence[tuple[int, int, int, int, int]],
) -> list[tuple[int, int, int, int, int, bool]]:
    """Collapse an upper-face and aligned lower-mouth false detection.

    Broad smiles can make the frontal Haar cascade report the eyes/forehead and
    mouth as separate faces. The geometry below is intentionally narrow so
    vertically stacked people in separate gallery tiles remain independent.
    """

    ordered = sorted(
        ((*map(int, candidate[:5]),) for candidate in candidates),
        key=lambda item: item[2] * item[3],
        reverse=True,
    )
    consumed: set[int] = set()
    output: list[tuple[int, int, int, int, int, bool]] = []
    for index, primary in enumerate(ordered):
        if index in consumed:
            continue
        x, y, width, height, direction = primary
        merged = (x, y, width, height, direction, False)
        if direction == 0:
            for other_index, fragment in enumerate(ordered):
                if other_index == index or other_index in consumed or fragment[4] != 0:
                    continue
                fx, fy, fwidth, fheight, _ = fragment
                if fy <= y:
                    continue
                size_ratio = min(width * height, fwidth * fheight) / max(width * height, fwidth * fheight, 1)
                horizontal_overlap = max(0, min(x + width, fx + fwidth) - max(x, fx))
                overlap_ratio = horizontal_overlap / max(min(width, fwidth), 1)
                center_delta_x = abs((x + width / 2.0) - (fx + fwidth / 2.0))
                vertical_gap = fy - (y + height)
                center_delta_y = abs((y + height / 2.0) - (fy + fheight / 2.0))
                same_face_fragment = bool(
                    0.45 <= size_ratio <= 0.85
                    and overlap_ratio >= 0.75
                    and center_delta_x <= 0.20 * max(width, fwidth)
                    and -0.12 * height <= vertical_gap <= 0.35 * height
                    and 0.65 * height <= center_delta_y <= 1.25 * height
                )
                if not same_face_fragment:
                    continue
                left = min(x, fx)
                top = min(y, fy)
                right = max(x + width, fx + fwidth)
                bottom = max(y + height, fy + fheight)
                merged = (left, top, right - left, bottom - top, direction, True)
                consumed.add(other_index)
                break
        output.append(merged)
    return output


def _pixel_box_iou(first: Sequence[int], second: Sequence[int]) -> float:
    first_x, first_y, first_width, first_height = map(int, first)
    second_x, second_y, second_width, second_height = map(int, second)
    left = max(first_x, second_x)
    top = max(first_y, second_y)
    right = min(first_x + first_width, second_x + second_width)
    bottom = min(first_y + first_height, second_y + second_height)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = first_width * first_height + second_width * second_height - intersection
    return float(intersection / union) if union > 0 else 0.0


def _blendshape_to_openface_aus(blendshapes) -> dict[str, float]:
    scores = {getattr(item, "category_name", ""): float(getattr(item, "score", 0.0)) for item in blendshapes or []}
    mapping = {
        "AU01_r": scores.get("browInnerUp", 0.0),
        "AU02_r": max(scores.get("browOuterUpLeft", 0.0), scores.get("browOuterUpRight", 0.0)),
        "AU04_r": max(scores.get("browDownLeft", 0.0), scores.get("browDownRight", 0.0)),
        "AU05_r": max(scores.get("eyeWideLeft", 0.0), scores.get("eyeWideRight", 0.0)),
        "AU06_r": max(scores.get("cheekSquintLeft", 0.0), scores.get("cheekSquintRight", 0.0)),
        "AU07_r": max(scores.get("eyeSquintLeft", 0.0), scores.get("eyeSquintRight", 0.0)),
        "AU10_r": max(scores.get("mouthUpperUpLeft", 0.0), scores.get("mouthUpperUpRight", 0.0)),
        "AU12_r": max(scores.get("mouthSmileLeft", 0.0), scores.get("mouthSmileRight", 0.0)),
        "AU15_r": max(scores.get("mouthFrownLeft", 0.0), scores.get("mouthFrownRight", 0.0)),
        "AU20_r": max(scores.get("mouthStretchLeft", 0.0), scores.get("mouthStretchRight", 0.0)),
        "AU25_r": scores.get("mouthClose", 0.0),
        "AU26_r": scores.get("jawOpen", 0.0),
        "AU45_r": max(scores.get("eyeBlinkLeft", 0.0), scores.get("eyeBlinkRight", 0.0)),
    }
    for name, value in list(mapping.items()):
        if name.endswith("_r"):
            mapping[name.replace("_r", "_c")] = 1.0 if float(value) >= 0.4 else 0.0
    return mapping


def _matrix_rotation_proxy(matrix_groups, index: int) -> float:
    try:
        matrix = matrix_groups[index]
        return float(matrix[1][0] - matrix[0][1])
    except Exception:
        return 0.0


def _frame_quality(rgb_frame) -> dict[str, float]:
    import cv2
    import numpy as np

    prepare_opencv(cv2)
    array = np.asarray(rgb_frame)
    try:
        gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var() / 1000.0)
        brightness = float(gray.mean() / 255.0)
    except cv2.error:
        gray = array.mean(axis=2) if array.ndim == 3 else array
        brightness = float(gray.mean() / 255.0) if gray.size else 0.0
        sharpness = 0.0
    return {"brightness": brightness, "sharpness": sharpness}


def _read_frame_at(capture, time_seconds: float):
    import cv2

    prepare_opencv(cv2)
    capture.set(cv2.CAP_PROP_POS_MSEC, max(float(time_seconds), 0.0) * 1000.0)
    ok, frame = capture.read()
    if not ok:
        return None
    try:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    except cv2.error:
        return frame[:, :, ::-1].copy()


def _resize_rgb(rgb_frame, image_size: int, preserve_aspect: bool = False):
    import cv2

    prepare_opencv(cv2)
    if image_size <= 0:
        return rgb_frame
    if preserve_aspect:
        height, width = rgb_frame.shape[:2]
        scale = image_size / max(width, height, 1)
        target = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    else:
        target = (image_size, image_size)
    try:
        return cv2.resize(rgb_frame, target, interpolation=cv2.INTER_AREA)
    except cv2.error:
        import numpy as np
        from PIL import Image

        return np.asarray(Image.fromarray(rgb_frame).resize(target))


def extract_audience_window_sequence(
    video_path: str | Path,
    window: VideoWindow,
    extractor: AudienceVideoFeatureExtractor,
    frames_per_window: int,
) -> tuple["object", dict[str, object], list["object"], list[dict[str, object]]]:
    """Extract audience-level and per-person sequences from a video window."""
    import cv2
    import numpy as np

    prepare_opencv(cv2)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    duration = max(window.end_seconds - window.start_seconds, 1e-6)
    times = [window.start_seconds + (index + 0.5) * duration / frames_per_window for index in range(frames_per_window)]
    sequence_rows = []
    face_counts = []
    brightness_values = []
    sharpness_values = []
    contact_frames = []
    observation_frames: list[list[FaceObservation]] = []
    for time_seconds in times:
        rgb = _read_frame_at(capture, time_seconds)
        if rgb is None:
            continue
        rgb, brightness, sharpness, observations = _prepare_extractor_frame(extractor, rgb)
        contact_frames.append(rgb)
        brightness_values.append(brightness)
        sharpness_values.append(sharpness)
        observation_frames.append(observations)
        face_rows = [observation.features for observation in observations]
        face_counts.append(len(observations))
        sequence_rows.append(aggregate_openface_rows(face_rows, extractor.columns))
    capture.release()
    while len(sequence_rows) < frames_per_window:
        sequence_rows.append({column: 0.0 for column in extractor.columns})
        face_counts.append(0)
        observation_frames.append([])
    sequence = np.asarray([[float(row.get(column, 0.0)) for column in extractor.columns] for row in sequence_rows], dtype="float32")
    frames_seen = len(face_counts)
    detection_rate = sum(1 for count in face_counts if count > 0) / frames_seen if frames_seen else 0.0
    metadata = {
        "frames_requested": frames_per_window,
        "frames_decoded": len(contact_frames),
        "detection_rate": round(float(detection_rate), 6),
        "average_faces": round(float(sum(face_counts) / frames_seen), 6) if frames_seen else 0.0,
        "current_faces": int(face_counts[-1]) if face_counts else 0,
        "max_faces": int(max(face_counts)) if face_counts else 0,
        "brightness": round(float(sum(brightness_values) / len(brightness_values)), 6) if brightness_values else 0.0,
        "sharpness": round(float(sum(sharpness_values) / len(sharpness_values)), 6) if sharpness_values else 0.0,
        "detector_backend": extractor.backend if not extractor._landmarker_error else f"{extractor.backend}; fallback={extractor._landmarker_error}",
    }
    individual_sequences = _individual_frame_sequences_from_observations(
        observation_frames=observation_frames,
        columns=extractor.columns,
        brightness=float(metadata["brightness"]),
        sharpness=float(metadata["sharpness"]),
        detector_backend=str(metadata["detector_backend"]),
        contact_frames=contact_frames,
    )
    return sequence, metadata, contact_frames, individual_sequences


def extract_audience_frame_sequence(
    frames: Sequence[object],
    extractor: AudienceVideoFeatureExtractor,
    frames_per_window: int,
) -> tuple["object", dict[str, object], list["object"]]:
    """Extract a fixed-length audience-level sequence from in-memory RGB frames."""
    sequence, metadata, contact_frames, _ = extract_audience_frame_sequences(frames, extractor, frames_per_window)
    return sequence, metadata, contact_frames


def extract_audience_frame_sequences(
    frames: Sequence[object],
    extractor: AudienceVideoFeatureExtractor,
    frames_per_window: int,
) -> tuple["object", dict[str, object], list["object"], list[dict[str, object]]]:
    """Extract audience-level and per-person sequences from one shared detection pass."""
    import numpy as np

    if frames_per_window <= 0:
        raise ValueError("frames_per_window must be positive.")
    if not frames:
        sequence = np.zeros((frames_per_window, len(extractor.columns)), dtype="float32")
        return sequence, {
            "frames_requested": frames_per_window,
            "frames_decoded": 0,
            "detection_rate": 0.0,
            "average_faces": 0.0,
            "current_faces": 0,
            "max_faces": 0,
            "brightness": 0.0,
            "sharpness": 0.0,
            "detector_backend": extractor.backend,
        }, [], []
    indices = [round(index * (len(frames) - 1) / max(frames_per_window - 1, 1)) for index in range(frames_per_window)]
    sequence_rows = []
    face_counts = []
    brightness_values = []
    sharpness_values = []
    contact_frames = []
    observation_frames: list[list[FaceObservation]] = []
    for index in indices:
        frame = frames[min(index, len(frames) - 1)]
        rgb, brightness, sharpness, observations = _prepare_extractor_frame(extractor, frame)
        contact_frames.append(rgb)
        brightness_values.append(brightness)
        sharpness_values.append(sharpness)
        observation_frames.append(observations)
        face_rows = [observation.features for observation in observations]
        face_counts.append(len(observations))
        sequence_rows.append(aggregate_openface_rows(face_rows, extractor.columns))
    sequence = np.asarray([[float(row.get(column, 0.0)) for column in extractor.columns] for row in sequence_rows], dtype="float32")
    frames_seen = len(face_counts)
    detection_rate = sum(1 for count in face_counts if count > 0) / frames_seen if frames_seen else 0.0
    metadata = {
        "frames_requested": frames_per_window,
        "frames_decoded": len(contact_frames),
        "detection_rate": round(float(detection_rate), 6),
        "average_faces": round(float(sum(face_counts) / frames_seen), 6) if frames_seen else 0.0,
        "current_faces": int(face_counts[-1]) if face_counts else 0,
        "max_faces": int(max(face_counts)) if face_counts else 0,
        "brightness": round(float(sum(brightness_values) / len(brightness_values)), 6) if brightness_values else 0.0,
        "sharpness": round(float(sum(sharpness_values) / len(sharpness_values)), 6) if sharpness_values else 0.0,
        "detector_backend": extractor.backend if not extractor._landmarker_error else f"{extractor.backend}; fallback={extractor._landmarker_error}",
    }
    individual_sequences = _individual_frame_sequences_from_observations(
        observation_frames=observation_frames,
        columns=extractor.columns,
        brightness=float(metadata["brightness"]),
        sharpness=float(metadata["sharpness"]),
        detector_backend=str(metadata["detector_backend"]),
    )
    return sequence, metadata, contact_frames, individual_sequences


def _prepare_extractor_frame(
    extractor: AudienceVideoFeatureExtractor,
    frame: object,
) -> tuple[object, float, float, list[FaceObservation]]:
    """Use an extractor cache when available and preserve lightweight test adapters."""

    prepare = getattr(extractor, "prepare_frame", None)
    if callable(prepare):
        prepared = prepare(frame)
        return (
            prepared.rgb,
            float(prepared.brightness),
            float(prepared.sharpness),
            list(prepared.observations),
        )
    rgb = _pil_or_array_to_rgb_array(frame)
    rgb = _resize_rgb(
        rgb,
        extractor.image_size,
        preserve_aspect=getattr(extractor, "preserve_aspect", False),
    )
    quality = _frame_quality(rgb)
    return (
        rgb,
        float(quality["brightness"]),
        float(quality["sharpness"]),
        list(extractor.frame_observations(rgb)),
    )


def _individual_frame_sequences_from_observations(
    observation_frames: Sequence[Sequence[FaceObservation]],
    columns: Sequence[str],
    brightness: float,
    sharpness: float,
    detector_backend: str,
    contact_frames: Sequence[object] | None = None,
) -> list[dict[str, object]]:
    """Turn short local face tracks into one model sequence per visible person."""
    import numpy as np

    frame_count = max(len(observation_frames), 1)
    tracks = track_face_observations(
        observation_frames,
        max_gap_frames=max(1, min(6, frame_count // 4)),
    )
    group_current_faces = len(observation_frames[-1]) if observation_frames else 0
    output: list[dict[str, object]] = []
    for track in tracks:
        visible = [observation for observation in track.observations if observation is not None]
        if not visible:
            continue
        current = track.observations[-1] if track.observations else None
        latest = current or track.latest_observation()
        if latest is None:
            continue
        sequence_rows = [
            {column: float(observation.features.get(column, 0.0)) for column in columns}
            if observation is not None
            else {column: 0.0 for column in columns}
            for observation in track.observations
        ]
        sequence = np.asarray(
            [[float(row.get(column, 0.0)) for column in columns] for row in sequence_rows],
            dtype="float32",
        )
        left, top, right, bottom = latest.bbox
        center_x = (left + right) / 2.0
        position = "left" if center_x < 0.34 else "right" if center_x > 0.66 else "center"
        detection_rate = len(visible) / frame_count
        hand_near_values = [float(observation.context.get("heuristic_hand_near_face", 0.0)) for observation in visible]
        head_support_values = [float(observation.context.get("heuristic_head_support", 0.0)) for observation in visible]
        pose_reliability_values = [
            float(observation.context.get("pose_evidence_reliable", 1.0))
            for observation in visible
        ]
        pose_evidence_rate = (
            sum(pose_reliability_values) / len(pose_reliability_values)
            if pose_reliability_values
            else 1.0
        )
        raw_pose_observations = [
            observation
            for observation in visible
            if float(observation.context.get("raw_gallery_pose_available", 0.0) or 0.0)
            >= 0.5
        ]
        raw_yaw_values = [
            abs(float(observation.context.get("raw_gallery_pose_Ry", 0.0) or 0.0))
            for observation in raw_pose_observations
        ]
        raw_pitch_signed_values = [
            float(observation.context.get("raw_gallery_pose_Rx", 0.0) or 0.0)
            for observation in raw_pose_observations
        ]
        raw_pitch_values = [abs(value) for value in raw_pitch_signed_values]
        crop_pose_observations = [
            observation
            for observation in visible
            if float(observation.context.get("crop_local_pose_available", 0.0) or 0.0)
            >= 0.5
        ]
        crop_yaw_signed_values = [
            float(observation.context.get("crop_local_pose_Ry", 0.0) or 0.0)
            for observation in crop_pose_observations
        ]
        crop_pitch_signed_values = [
            float(observation.context.get("crop_local_pose_Rx", 0.0) or 0.0)
            for observation in crop_pose_observations
        ]
        crop_yaw_values = [abs(value) for value in crop_yaw_signed_values]
        crop_pitch_values = [abs(value) for value in crop_pitch_signed_values]
        current_features = dict(current.features) if current is not None else {}
        current_context = dict(current.context) if current is not None else {}
        current_raw_pose = bool(
            current is not None
            and float(current_context.get("raw_gallery_pose_available", 0.0) or 0.0)
            >= 0.5
        )
        current_crop_pose = bool(
            current is not None
            and float(current_context.get("crop_local_pose_available", 0.0) or 0.0)
            >= 0.5
        )
        metadata = {
            "local_track_id": f"local_{track.local_id}",
            "frames_requested": frame_count,
            "frames_decoded": frame_count,
            "detection_rate": round(float(detection_rate), 6),
            # Per-person views have either one tracked face or no face in a frame.
            "average_faces": round(float(detection_rate), 6),
            "current_faces": 1 if current is not None else 0,
            "max_faces": 1,
            "group_current_faces": int(group_current_faces),
            "brightness": round(float(brightness), 6),
            "sharpness": round(float(sharpness), 6),
            "detector_backend": detector_backend,
            "detector_source": latest.source,
            "pose_evidence_reliable": bool(pose_evidence_rate >= 0.999),
            "pose_evidence_rate": round(float(pose_evidence_rate), 6),
            "raw_gallery_pose_available": current_raw_pose,
            "raw_gallery_pose_rate": round(len(raw_pose_observations) / frame_count, 6),
            "raw_head_yaw_mean": round(
                float(sum(raw_yaw_values) / len(raw_yaw_values)) if raw_yaw_values else 0.0,
                6,
            ),
            "raw_head_yaw_recent_mean": round(
                float(sum(raw_yaw_values[-2:]) / len(raw_yaw_values[-2:]))
                if raw_yaw_values
                else 0.0,
                6,
            ),
            "raw_head_yaw_sustained_rate": round(
                sum(1 for value in raw_yaw_values if value >= 0.08) / frame_count,
                6,
            ),
            "raw_head_pitch_mean": round(
                float(sum(raw_pitch_values) / len(raw_pitch_values))
                if raw_pitch_values
                else 0.0,
                6,
            ),
            "raw_head_pitch_recent_mean": round(
                float(sum(raw_pitch_values[-2:]) / len(raw_pitch_values[-2:]))
                if raw_pitch_values
                else 0.0,
                6,
            ),
            "raw_head_pitch_recent_signed_mean": round(
                float(
                    sum(raw_pitch_signed_values[-2:])
                    / len(raw_pitch_signed_values[-2:])
                )
                if raw_pitch_signed_values
                else 0.0,
                6,
            ),
            "raw_head_pitch_upward_peak": round(
                float(min(raw_pitch_signed_values)) if raw_pitch_signed_values else 0.0,
                6,
            ),
            "raw_head_pitch_downward_peak": round(
                float(max(raw_pitch_signed_values)) if raw_pitch_signed_values else 0.0,
                6,
            ),
            "raw_head_pitch_sustained_rate": round(
                sum(1 for value in raw_pitch_values if value >= 0.035) / frame_count,
                6,
            ),
            "latest_crop_pose_available": current_crop_pose,
            "crop_pose_rate": round(len(crop_pose_observations) / frame_count, 6),
            "crop_head_yaw_recent_mean": round(
                float(sum(crop_yaw_values[-2:]) / len(crop_yaw_values[-2:]))
                if crop_yaw_values
                else 0.0,
                6,
            ),
            "crop_head_pitch_recent_mean": round(
                float(sum(crop_pitch_values[-2:]) / len(crop_pitch_values[-2:]))
                if crop_pitch_values
                else 0.0,
                6,
            ),
            "latest_crop_head_pitch_signed": round(
                float(current_context.get("crop_local_pose_Rx", 0.0) or 0.0),
                6,
            ),
            "latest_crop_head_yaw_signed": round(
                float(current_context.get("crop_local_pose_Ry", 0.0) or 0.0),
                6,
            ),
            "latest_crop_gaze_x": round(
                float(current_context.get("crop_local_gaze_angle_x", 0.0) or 0.0),
                6,
            ),
            "latest_crop_gaze_y": round(
                float(current_context.get("crop_local_gaze_angle_y", 0.0) or 0.0),
                6,
            ),
            "latest_observation_current": current is not None,
            "latest_expression_available": bool(
                current is not None
                and current.source.startswith("mediapipe_face_landmarker")
            ),
            "latest_raw_head_pitch_signed": round(
                float(current_context.get("raw_gallery_pose_Rx", 0.0) or 0.0),
                6,
            ),
            "latest_raw_head_yaw_signed": round(
                float(current_context.get("raw_gallery_pose_Ry", 0.0) or 0.0),
                6,
            ),
            "latest_raw_gaze_x": round(
                float(current_context.get("raw_gallery_gaze_angle_x", 0.0) or 0.0),
                6,
            ),
            "latest_raw_gaze_y": round(
                float(current_context.get("raw_gallery_gaze_angle_y", 0.0) or 0.0),
                6,
            ),
            "latest_head_tilt_signed": round(
                float(current_features.get("pose_Rz", 0.0) or 0.0),
                6,
            ),
            "latest_eye_squint": round(
                float(current_features.get("AU07_r", 0.0) or 0.0),
                6,
            ),
            "latest_eye_closed": round(
                float(current_features.get("AU45_r", 0.0) or 0.0),
                6,
            ),
            "latest_brow_down": round(
                float(current_features.get("AU04_r", 0.0) or 0.0),
                6,
            ),
            "latest_frown": round(
                float(current_features.get("AU15_r", 0.0) or 0.0),
                6,
            ),
            "latest_smile": round(
                float(current_features.get("AU12_r", 0.0) or 0.0),
                6,
            ),
            "visible_now": current is not None,
            "bbox_left": round(float(left), 6),
            "bbox_top": round(float(top), 6),
            "bbox_right": round(float(right), 6),
            "bbox_bottom": round(float(bottom), 6),
            "bbox_center_x": round(float(center_x), 6),
            "bbox_center_y": round(float((top + bottom) / 2.0), 6),
            "screen_position": position,
            "heuristic_hand_near_face": round(
                float(sum(hand_near_values) / len(hand_near_values)) if hand_near_values else 0.0,
                6,
            ),
            "heuristic_head_support": round(
                float(sum(head_support_values) / len(head_support_values)) if head_support_values else 0.0,
                6,
            ),
            "hand_support_detection_rate": round(
                sum(1 for value in head_support_values if value >= 0.35) / frame_count,
                6,
            ),
        }
        item: dict[str, object] = {"sequence": sequence, "metadata": metadata}
        latest_index = next(
            (index for index in range(len(track.observations) - 1, -1, -1) if track.observations[index] is not None),
            None,
        )
        if contact_frames is not None and latest_index is not None and latest_index < len(contact_frames):
            item["_thumbnail_frame"] = _crop_face_thumbnail(contact_frames[latest_index], latest.bbox)
        output.append(item)
    return _deduplicate_person_sequences(output)


def _hand_context_for_face(
    face_bbox: Sequence[float],
    hands: Sequence[Sequence[Sequence[float]]],
) -> dict[str, float]:
    """Estimate hand-to-face and head-support proximity for one detected face.

    The cue is deliberately geometric and contextual. It is not fed into the
    trained OpenFace-compatible feature vector and must not be treated as an
    engagement label by itself.
    """

    left, top, right, bottom = (float(value) for value in face_bbox[:4])
    width = max(right - left, 1e-6)
    height = max(bottom - top, 1e-6)
    near_box = (
        left - 0.35 * width,
        top - 0.12 * height,
        right + 0.35 * width,
        bottom + 0.45 * height,
    )
    anchor_indices = (0, 1, 2, 5, 9, 13, 17, 4, 8, 12, 16, 20)
    best_near = 0.0
    best_support = 0.0
    for hand in hands:
        points = [
            (float(point[0]), float(point[1]))
            for point in hand
            if len(point) >= 2
        ]
        if not points:
            continue
        anchors = [points[index] for index in anchor_indices if index < len(points)]
        if not anchors:
            anchors = points
        near_count = sum(
            1
            for x, y in anchors
            if near_box[0] <= x <= near_box[2] and near_box[1] <= y <= near_box[3]
        )
        near_score = near_count / max(len(anchors), 1)
        palm_indices = (0, 1, 5, 9, 13, 17)
        palm = [points[index] for index in palm_indices if index < len(points)] or anchors
        palm_x = sum(point[0] for point in palm) / len(palm)
        palm_y = sum(point[1] for point in palm) / len(palm)
        lower_contact = palm_y >= top + 0.42 * height
        side_contact = palm_x <= left + 0.28 * width or palm_x >= right - 0.28 * width
        support_score = near_score if near_score >= 0.25 and (lower_contact or side_contact) else 0.0
        best_near = max(best_near, near_score)
        best_support = max(best_support, support_score)
    return {
        "heuristic_hand_near_face": round(_clamp(best_near, 0.0, 1.0), 6),
        "heuristic_head_support": round(_clamp(best_support, 0.0, 1.0), 6),
    }


def _deduplicate_person_sequences(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Drop short duplicate face fragments before assigning persistent ids."""

    eligible = [
        dict(row)
        for row in rows
        if float(dict(row.get("metadata", {})).get("detection_rate", 0.0)) >= 0.20
    ]
    kept: list[dict[str, object]] = []
    for row in sorted(
        eligible,
        key=lambda item: float(dict(item.get("metadata", {})).get("detection_rate", 0.0)),
        reverse=True,
    ):
        metadata = dict(row.get("metadata", {}))
        center = (
            float(metadata.get("bbox_center_x", 0.5)),
            float(metadata.get("bbox_center_y", 0.5)),
        )
        duplicate = False
        for existing in kept:
            existing_metadata = dict(existing.get("metadata", {}))
            existing_center = (
                float(existing_metadata.get("bbox_center_x", 0.5)),
                float(existing_metadata.get("bbox_center_y", 0.5)),
            )
            if math.hypot(center[0] - existing_center[0], center[1] - existing_center[1]) < 0.085:
                duplicate = True
                break
        if not duplicate:
            kept.append(row)
    return sorted(kept, key=lambda item: float(dict(item.get("metadata", {})).get("bbox_center_x", 0.5)))


def _crop_face_thumbnail(frame: object, bbox: tuple[float, float, float, float], padding: float = 0.28):
    """Return a padded RGB face crop for the human-review interface."""
    import numpy as np

    rgb = _pil_or_array_to_rgb_array(frame)
    height, width = rgb.shape[:2]
    left, top, right, bottom = bbox
    box_width = max(right - left, 0.02)
    box_height = max(bottom - top, 0.02)
    padded_left = max(0.0, left - box_width * padding)
    padded_top = max(0.0, top - box_height * padding)
    padded_right = min(1.0, right + box_width * padding)
    padded_bottom = min(1.0, bottom + box_height * padding)
    x1 = max(0, min(width - 1, int(round(padded_left * width))))
    y1 = max(0, min(height - 1, int(round(padded_top * height))))
    x2 = max(x1 + 1, min(width, int(round(padded_right * width))))
    y2 = max(y1 + 1, min(height, int(round(padded_bottom * height))))
    return np.asarray(rgb[y1:y2, x1:x2]).copy()


class AudienceFeedbackModel:
    """Load the CMOSE temporal model and score raw-video feature windows."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
        calibration_json: str | Path | None = DEFAULT_CALIBRATION_JSON,
        temperature: float | None = None,
        policy_json: str | Path | None = DEFAULT_POLICY_JSON,
        device: str | None = None,
    ) -> None:
        import numpy as np
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.checkpoint_path = str(checkpoint_path)
        self.checkpoint = checkpoint
        self.candidate = candidate_from_mapping(checkpoint["candidate"])
        self.sequence_columns = [str(column) for column in checkpoint["sequence_columns"]]
        self.sequence_mean = np.asarray(checkpoint["sequence_mean"], dtype="float32")
        self.sequence_std = np.asarray(checkpoint["sequence_std"], dtype="float32")
        self.static_mean = np.asarray(checkpoint["static_scaler"]["mean"], dtype="float32")
        self.temperature = load_temperature(calibration_json, temperature)
        self.policy = load_confidence_policy(policy_json)
        self.model = build_temporal_openface_model(len(self.sequence_columns), len(self.static_mean), self.candidate).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def predict_sequence(self, sequence) -> dict[str, object]:
        import numpy as np
        import torch

        normalized = ((np.asarray(sequence, dtype="float32") - self.sequence_mean) / self.sequence_std).astype("float32")
        static = np.zeros((len(self.static_mean),), dtype="float32")
        with torch.no_grad():
            logits = self.model(
                torch.tensor(normalized[None, :, :], dtype=torch.float32, device=self.device),
                torch.tensor(static[None, :], dtype=torch.float32, device=self.device),
            )
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0].tolist()
        if self.temperature is not None:
            probabilities = temperature_scale_probabilities([probabilities], self.temperature)[0].tolist()
        feedback = prediction_feedback_summary(probabilities)
        row: dict[str, object] = {**feedback}
        for index, probability in enumerate(probabilities):
            row[f"prob_{index}"] = round(float(probability), 8)
        if self.temperature is not None:
            row["temperature"] = round(float(self.temperature), 8)
            row["calibrated_confidence"] = round(float(feedback["confidence"]), 8)
        row.update(apply_confidence_policy(row, self.policy))
        return row


def analyze_video(
    video_path: str | Path,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    calibration_json: str | Path | None = DEFAULT_CALIBRATION_JSON,
    policy_json: str | Path | None = DEFAULT_POLICY_JSON,
    calibrator_path: str | Path | None = DEFAULT_CALIBRATOR_PATH,
    landmarker_model: str | Path = DEFAULT_LANDMARKER_MODEL,
    window_seconds: float = 10.0,
    stride_seconds: float = 5.0,
    frames_per_window: int = 32,
    image_size: int = 512,
    max_faces: int = 8,
    safety: RuntimeSafetyConfig | None = None,
    behavior_policy: str = "balanced",
    scoring_mode: str = "heuristic",
    device: str | None = None,
) -> dict[str, object]:
    """Run raw-video audience feedback analysis."""
    import cv2

    prepare_opencv(cv2)
    video = Path(video_path)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if fps > 0 and frame_count > 0 else float(window_seconds)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()
    windows = sample_video_windows(duration, window_seconds, stride_seconds)
    if scoring_mode not in {"heuristic", "cmose_model", "hybrid_guarded"}:
        raise ValueError("scoring_mode must be one of: heuristic, cmose_model, hybrid_guarded.")
    model = None
    calibrator = load_calibrator(calibrator_path)
    policy = load_confidence_policy(policy_json)
    columns = list(OPENFACE_SEQUENCE_COLUMNS)
    if scoring_mode in {"cmose_model", "hybrid_guarded"}:
        model = AudienceFeedbackModel(checkpoint_path, calibration_json=calibration_json, policy_json=policy_json, device=device)
        columns = model.sequence_columns
        policy = model.policy
    extractor = AudienceVideoFeatureExtractor(columns, landmarker_model=landmarker_model, max_faces=max_faces, image_size=image_size)
    safety_config = safety or RuntimeSafetyConfig()
    behavior_config = runtime_behavior_config(behavior_policy)
    rows = []
    individual_rows: list[dict[str, object]] = []
    individual_thumbnails: list[dict[str, object]] = []
    person_tracker = AudienceMemberTracker()
    contact_frames = []
    for window in windows:
        sequence, metadata, frames, individual_sequences = extract_audience_window_sequence(
            video,
            window,
            extractor,
            frames_per_window,
        )
        if not contact_frames and frames:
            contact_frames = frames[: min(8, len(frames))]
        heuristic_prediction = heuristic_prediction_from_sequence(sequence, columns, metadata, policy)
        if scoring_mode == "heuristic":
            prediction = heuristic_prediction
        elif scoring_mode == "cmose_model":
            assert model is not None
            prediction = {**model.predict_sequence(sequence), "scoring_mode": "cmose_model"}
        else:
            assert model is not None
            model_prediction = model.predict_sequence(sequence)
            prediction = _hybrid_guarded_prediction(heuristic_prediction, model_prediction)
        prediction = apply_runtime_safety(
            prediction,
            detection_rate=float(metadata["detection_rate"]),
            average_faces=float(metadata["average_faces"]),
            brightness=float(metadata["brightness"]),
            sharpness=float(metadata["sharpness"]),
            config=safety_config,
            current_faces=float(metadata.get("current_faces", 0.0)),
        )
        prediction = apply_behavior_signal_guards({**metadata, **prediction})
        if calibrator is not None and prediction.get("policy_status") != POLICY_NO_SIGNAL:
            prediction = predict_calibrated_row({**metadata, **prediction}, calibrator)
        rows.append(
            {
                "window_index": window.index,
                "start_seconds": window.start_seconds,
                "end_seconds": window.end_seconds,
                **metadata,
                **prediction,
            }
        )
        person_candidates: list[dict[str, object]] = []
        for tracked in individual_sequences:
            person_sequence = tracked["sequence"]
            person_metadata = dict(tracked["metadata"])
            person_heuristic = heuristic_prediction_from_sequence(person_sequence, columns, person_metadata, policy)
            if scoring_mode == "heuristic":
                person_prediction = person_heuristic
            elif scoring_mode == "cmose_model":
                assert model is not None
                person_prediction = {**model.predict_sequence(person_sequence), "scoring_mode": "cmose_model"}
            else:
                assert model is not None
                person_model_prediction = model.predict_sequence(person_sequence)
                person_prediction = _hybrid_guarded_prediction(person_heuristic, person_model_prediction)
            person_prediction = apply_runtime_safety(
                person_prediction,
                detection_rate=float(person_metadata["detection_rate"]),
                average_faces=float(person_metadata["average_faces"]),
                brightness=float(person_metadata["brightness"]),
                sharpness=float(person_metadata["sharpness"]),
                config=safety_config,
                current_faces=float(person_metadata.get("current_faces", 0.0)),
            )
            person_prediction = apply_behavior_signal_guards({**person_metadata, **person_prediction})
            if calibrator is not None and person_prediction.get("policy_status") != POLICY_NO_SIGNAL:
                person_prediction = predict_calibrated_row({**person_metadata, **person_prediction}, calibrator)
            person_candidates.append(
                {
                    "window_index": window.index,
                    "start_seconds": window.start_seconds,
                    "end_seconds": window.end_seconds,
                    "behavior_policy": behavior_config.mode,
                    **person_metadata,
                    **person_prediction,
                    "_thumbnail_frame": tracked.get("_thumbnail_frame"),
                }
            )
        assigned_people = person_tracker.assign(person_candidates, window.index)
        for person in assigned_people:
            thumbnail = person.pop("_thumbnail_frame", None)
            person_id = str(person["audience_member_id"])
            thumbnail_name = f"window_{window.index:03d}_{person_id}.jpg"
            if thumbnail is not None:
                person["thumbnail_artifact"] = thumbnail_name
                individual_thumbnails.append({"name": thumbnail_name, "image": thumbnail})
            else:
                person["thumbnail_artifact"] = ""
            individual_rows.append(person)
    rows = apply_temporal_behavior_guards(rows, behavior_policy=behavior_config)
    guarded_individual_rows: list[dict[str, object]] = []
    member_ids = sorted({str(row.get("audience_member_id", "")) for row in individual_rows if row.get("audience_member_id")})
    for member_id in member_ids:
        member_rows = sorted(
            (row for row in individual_rows if str(row.get("audience_member_id", "")) == member_id),
            key=lambda row: int(row.get("window_index", 0)),
        )
        guarded_individual_rows.extend(apply_temporal_behavior_guards(member_rows, behavior_policy=behavior_config))
    individual_rows = sorted(
        guarded_individual_rows,
        key=lambda row: (int(row.get("window_index", 0)), int(row.get("color_slot", 1))),
    )
    room_aggregate_rows = aggregate_room_timeline(rows, individual_rows)
    return {
        "video_path": str(video),
        "duration_seconds": round(float(duration), 4),
        "fps": round(float(fps), 4),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "checkpoint": str(checkpoint_path),
        "temperature": model.temperature if model is not None else load_temperature(calibration_json),
        "scoring_mode": scoring_mode,
        "policy": {
            "show_threshold": policy.show_threshold,
            "observe_threshold": policy.observe_threshold,
            "state_thresholds": dict(policy.state_thresholds or {}),
        },
        "safety": {
            "min_detection_rate": safety_config.min_detection_rate,
            "min_average_faces": safety_config.min_average_faces,
            "min_current_faces": safety_config.min_current_faces,
            "min_brightness": safety_config.min_brightness,
            "min_sharpness": safety_config.min_sharpness,
        },
        "behavior_policy": {
            "mode": behavior_config.mode,
            "temporal_min_consecutive": behavior_config.temporal_min_consecutive,
            "live_min_consecutive": behavior_config.live_min_consecutive,
            "blank_low_probability": behavior_config.blank_low_probability,
        },
        "windows": rows,
        "individual_windows": individual_rows,
        "room_aggregate_windows": room_aggregate_rows,
        "summary": summarize_timeline(room_aggregate_rows),
        "pooled_summary": summarize_timeline(rows),
        "_contact_frames": contact_frames,
        "_individual_thumbnails": individual_thumbnails,
    }


def analyze_frames(
    frames: Sequence[object],
    policy_json: str | Path | None = DEFAULT_POLICY_JSON,
    calibrator_path: str | Path | None = DEFAULT_CALIBRATOR_PATH,
    landmarker_model: str | Path = DEFAULT_LANDMARKER_MODEL,
    frames_per_window: int = 8,
    image_size: int = 512,
    max_faces: int = 8,
    safety: RuntimeSafetyConfig | None = None,
    behavior_policy: str = "balanced",
    extractor: AudienceVideoFeatureExtractor | None = None,
) -> dict[str, object]:
    """Run the default raw-video product scorer on in-memory frames.

    ``extractor`` lets the live app retain one MediaPipe detector for a session,
    avoiding a costly model reload between camera updates.
    """
    policy = load_confidence_policy(policy_json)
    calibrator = load_calibrator(calibrator_path)
    active_extractor = extractor or AudienceVideoFeatureExtractor(
        OPENFACE_SEQUENCE_COLUMNS,
        landmarker_model=landmarker_model,
        max_faces=max_faces,
        image_size=image_size,
    )
    safety_config = safety or RuntimeSafetyConfig()
    behavior_config = runtime_behavior_config(behavior_policy)
    sequence, metadata, contact_frames, individual_sequences = extract_audience_frame_sequences(frames, active_extractor, frames_per_window)
    prediction = heuristic_prediction_from_sequence(sequence, active_extractor.columns, metadata, policy)
    prediction = apply_runtime_safety(
        prediction,
        detection_rate=float(metadata["detection_rate"]),
        average_faces=float(metadata["average_faces"]),
        brightness=float(metadata["brightness"]),
        sharpness=float(metadata["sharpness"]),
        config=safety_config,
        current_faces=float(metadata.get("current_faces", 0.0)),
    )
    prediction = apply_behavior_signal_guards({**metadata, **prediction})
    prediction_inputs: list[dict[str, object]] = [{**metadata, **prediction}]
    person_inputs: list[dict[str, object]] = []
    for index, tracked in enumerate(individual_sequences, start=1):
        person_sequence = tracked["sequence"]
        person_metadata = dict(tracked["metadata"])
        person_prediction = heuristic_prediction_from_sequence(person_sequence, active_extractor.columns, person_metadata, policy)
        person_prediction = apply_runtime_safety(
            person_prediction,
            detection_rate=float(person_metadata["detection_rate"]),
            average_faces=float(person_metadata["average_faces"]),
            brightness=float(person_metadata["brightness"]),
            sharpness=float(person_metadata["sharpness"]),
            config=safety_config,
            current_faces=float(person_metadata.get("current_faces", 0.0)),
        )
        person_prediction = apply_behavior_signal_guards({**person_metadata, **person_prediction})
        person_inputs.append({**person_metadata, **person_prediction, "person_index": index})

    prediction_inputs.extend(person_inputs)
    if calibrator is not None:
        eligible_indexes = [
            index
            for index, candidate in enumerate(prediction_inputs)
            if candidate.get("policy_status") != POLICY_NO_SIGNAL
        ]
        calibrated = predict_calibrated_rows(
            [prediction_inputs[index] for index in eligible_indexes],
            calibrator,
        )
        for index, calibrated_row in zip(eligible_indexes, calibrated):
            prediction_inputs[index] = calibrated_row

    prediction = prediction_inputs[0]
    row = {
        "window_index": 0,
        "start_seconds": 0.0,
        "end_seconds": 0.0,
        "behavior_policy": behavior_config.mode,
        **prediction,
    }
    individuals: list[dict[str, object]] = []
    for index, person_prediction in enumerate(prediction_inputs[1:], start=1):
        individuals.append(
            {
                "person_index": index,
                "window_index": 0,
                "start_seconds": 0.0,
                "end_seconds": 0.0,
                "behavior_policy": behavior_config.mode,
                **person_prediction,
            }
        )
    return {
        "video_path": "",
        "scoring_mode": "heuristic",
        "policy": {
            "show_threshold": policy.show_threshold,
            "observe_threshold": policy.observe_threshold,
            "state_thresholds": dict(policy.state_thresholds or {}),
        },
        "behavior_policy": {
            "mode": behavior_config.mode,
            "temporal_min_consecutive": behavior_config.temporal_min_consecutive,
            "live_min_consecutive": behavior_config.live_min_consecutive,
            "blank_low_probability": behavior_config.blank_low_probability,
        },
        "windows": [row],
        "individuals": individuals,
        "summary": summarize_timeline([row]),
        "_contact_frames": contact_frames,
    }


def _hybrid_guarded_prediction(heuristic: Mapping[str, object], model_prediction: Mapping[str, object]) -> dict[str, object]:
    output = {**heuristic}
    output["scoring_mode"] = "hybrid_guarded"
    output["cmose_model_feedback_3class"] = model_prediction.get("feedback_3class", "")
    output["cmose_model_confidence"] = model_prediction.get("confidence", 0.0)
    if heuristic.get("feedback_3class") != model_prediction.get("feedback_3class"):
        output["policy_status"] = "observe_more"
        output["policy_message"] = "Engagement cues disagree. Observe another few seconds before acting."
        output["runtime_quality_status"] = "guarded_disagreement"
        output["runtime_quality_reason"] = "heuristic and CMOSE-compatible model disagree"
    return output


def _pil_or_array_to_rgb_array(frame):
    import numpy as np

    try:
        from PIL import Image

        if isinstance(frame, Image.Image):
            return np.asarray(frame.convert("RGB"))
    except Exception:
        pass
    array = np.asarray(frame)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    if array.shape[-1] == 4:
        array = array[:, :, :3]
    return array.astype("uint8", copy=False)


def aggregate_individual_room_feedback(
    individuals: Sequence[Mapping[str, object]],
    pooled_row: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Average individual engagement while keeping concern cues separate.

    Confusion is attentive behavior, so it contributes the same engagement
    score as ``engaged``. It remains a separate presenter-action signal.
    Every visible person receives equal weight; confidence never lets one face
    dominate the room average.
    """

    pooled = dict(pooled_row or {})
    people = [
        dict(person)
        for person in individuals
        if person.get("visible_now", True) is not False
        and str(person.get("feedback_3class", "")) in ROOM_STATE_SCORES
    ]
    common = {
        key: pooled[key]
        for key in (
            "window_index",
            "start_seconds",
            "end_seconds",
            "detection_rate",
            "brightness",
            "sharpness",
            "detector_backend",
            "behavior_policy",
        )
        if key in pooled
    }
    pooled_diagnostics = {
        "pooled_feedback_3class": str(pooled.get("feedback_3class", "")),
        "pooled_policy_status": str(pooled.get("policy_status", "")),
        "pooled_confidence": round(float(pooled.get("confidence", 0.0) or 0.0), 8),
    }
    if not people:
        message = "No stable individual audience signals are available yet. Observe another moment."
        return {
            **common,
            "aggregation_method": ROOM_AGGREGATION_METHOD,
            "visible_people": 0,
            "average_faces": 0.0,
            "current_faces": 0,
            "max_faces": int(pooled.get("max_faces", 0) or 0),
            "room_engagement_score": 0.0,
            "room_engagement_percent": 0.0,
            "room_engagement_level": "unclear",
            "feedback_3class": "unclear",
            "feedback_action": "observe_more",
            "attention_needed": 0,
            "low_re_engage_count": 0,
            "confused_count": 0,
            "engaged_count": 0,
            "highly_engaged_count": 0,
            "confidence": 0.0,
            "policy_status": POLICY_NO_SIGNAL,
            "policy_message": message,
            "presenter_message": message,
            "room_title": "Room average unavailable",
            **pooled_diagnostics,
        }

    counts = {
        state: sum(str(person.get("feedback_3class")) == state for person in people)
        for state in ROOM_STATE_SCORES
    }
    visible_people = len(people)
    engagement_score = sum(ROOM_STATE_SCORES[str(person["feedback_3class"])] for person in people) / visible_people
    if engagement_score < 1.25:
        engagement_level = "low_re_engage"
    elif engagement_score >= 2.5:
        engagement_level = "highly_engaged"
    else:
        engagement_level = "engaged"

    low_count = counts["low_re_engage"]
    confused_count = counts["confused"]
    attention_needed = low_count + confused_count
    majority = (visible_people // 2) + 1
    confidence = sum(float(person.get("confidence", 0.0) or 0.0) for person in people) / visible_people
    known_count = sum(str(person.get("policy_status", "")) != POLICY_NO_SIGNAL for person in people)
    if known_count >= majority:
        policy_status = POLICY_SHOW
    elif known_count:
        policy_status = POLICY_OBSERVE
    else:
        policy_status = POLICY_NO_SIGNAL

    concern_priority = {"low_re_engage": 2, "confused": 1}
    concern_people = [
        person for person in people if str(person.get("feedback_3class", "")) in concern_priority
    ]
    focus = max(
        concern_people,
        key=lambda person: (
            concern_priority[str(person.get("feedback_3class"))],
            float(person.get("confidence", 0.0) or 0.0),
        ),
        default=None,
    )
    focus_name = str(focus.get("display_name", "a highlighted person")) if focus else ""

    if engagement_level == "low_re_engage" or low_count >= majority:
        action = "re_engage"
        message = (
            f"Room engagement averages low, with {low_count} of {visible_people} people appearing checked out. "
            "Pause, ask a question, or change the pace."
        )
    elif confused_count >= majority:
        action = "clarify"
        message = (
            f"Room engagement is present, but {confused_count} of {visible_people} people appear confused. "
            "Clarify the point or check understanding."
        )
    elif attention_needed:
        action = "monitor"
        details = []
        if low_count:
            details.append(f"{low_count} checked out")
        if confused_count:
            details.append(f"{confused_count} confused")
        detail_text = " and ".join(details)
        message = (
            f"Room engagement averages {engagement_level.replace('_', ' ')}, with {detail_text}. "
            f"Keep teaching and check {focus_name} if the signal continues."
        )
    elif engagement_level == "highly_engaged":
        action = "deepen"
        message = "Room engagement averages high. Continue and consider a deeper question or discussion."
    else:
        action = "continue"
        message = "Room engagement averages steady. Continue at the current pace."

    title_label = {
        "low_re_engage": "Low",
        "engaged": "Engaged",
        "highly_engaged": "Highly engaged",
    }[engagement_level]
    return {
        **common,
        "aggregation_method": ROOM_AGGREGATION_METHOD,
        "visible_people": visible_people,
        "average_faces": round(float(visible_people), 6),
        "current_faces": visible_people,
        "max_faces": max(visible_people, int(pooled.get("max_faces", 0) or 0)),
        "room_engagement_score": round(float(engagement_score), 6),
        "room_engagement_percent": round(float(engagement_score / 3.0), 6),
        "room_engagement_level": engagement_level,
        "feedback_3class": engagement_level,
        "feedback_action": action,
        "attention_needed": attention_needed,
        "low_re_engage_count": low_count,
        "confused_count": confused_count,
        "engaged_count": counts["engaged"],
        "highly_engaged_count": counts["highly_engaged"],
        "confidence": round(float(confidence), 8),
        "policy_status": policy_status,
        "policy_message": message,
        "presenter_message": message,
        "room_title": f"Room average: {title_label}",
        "focus_person_id": str(focus.get("audience_member_id", "")) if focus else "",
        **pooled_diagnostics,
    }


def aggregate_room_timeline(
    pooled_rows: Sequence[Mapping[str, object]],
    individual_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Build one equal-weight room row for every pooled timeline window."""

    people_by_window: dict[int, list[Mapping[str, object]]] = {}
    for person in individual_rows:
        index = int(person.get("window_index", 0))
        people_by_window.setdefault(index, []).append(person)
    return [
        aggregate_individual_room_feedback(
            people_by_window.get(int(pooled.get("window_index", 0)), []),
            pooled,
        )
        for pooled in pooled_rows
    ]


def summarize_timeline(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Summarize product timeline rows for a presenter view."""
    shown = [row for row in rows if row.get("policy_status") == "show_feedback"]
    if not rows:
        return {"windows": 0, "shown_windows": 0, "primary_message": "No windows analyzed."}
    if not shown:
        return {
            "windows": len(rows),
            "shown_windows": 0,
            "show_rate": 0.0,
            "average_faces": round(sum(float(row.get("average_faces", 0.0)) for row in rows) / len(rows), 4),
            "primary_feedback": "no_strong_signal",
            "primary_message": "No reliable audience signal yet. Reposition the camera or observe another few seconds.",
        }
    counts: dict[str, int] = {}
    for row in shown:
        state = str(row.get("feedback_3class", ""))
        counts[state] = counts.get(state, 0) + 1
    primary = max(counts, key=lambda key: (counts[key], key))
    low_count = counts.get("low_re_engage", 0)
    low_is_brief = primary == "low_re_engage" and low_count < max(3, math.ceil(0.25 * len(rows)))
    if low_is_brief:
        non_low_counts = {state: count for state, count in counts.items() if state != "low_re_engage"}
        if non_low_counts:
            priority = {"confused": 3, "engaged": 2, "highly_engaged": 1, "low_re_engage": 0}
            primary = max(non_low_counts, key=lambda key: (non_low_counts[key], priority.get(key, 0)))
        else:
            return {
                "windows": len(rows),
                "shown_windows": len(shown),
                "show_rate": round(len(shown) / len(rows), 6),
                "average_faces": round(sum(float(row.get("average_faces", 0.0)) for row in rows) / len(rows), 4),
                "max_faces": max(int(row.get("max_faces", 0)) for row in rows),
                "primary_feedback": "no_strong_signal",
                "primary_message": "Brief concern appeared, but not enough to summarize the audience as low engagement.",
                "feedback_counts": counts,
            }
    primary_rows = [row for row in shown if row.get("feedback_3class") == primary]
    primary_message = str(primary_rows[-1].get("policy_message", "")) if primary_rows else ""
    if low_is_brief and primary != "low_re_engage":
        primary_message = "Engagement is mostly visible, with brief concern cues. Keep teaching, but check understanding if concern repeats."
    return {
        "windows": len(rows),
        "shown_windows": len(shown),
        "show_rate": round(len(shown) / len(rows), 6),
        "average_faces": round(sum(float(row.get("average_faces", 0.0)) for row in rows) / len(rows), 4),
        "max_faces": max(int(row.get("max_faces", 0)) for row in rows),
        "primary_feedback": primary,
        "primary_message": primary_message,
        "feedback_counts": counts,
    }


def write_csv(path: str | Path, rows: Sequence[Mapping[str, object]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if str(key).startswith("_"):
                continue
            if key not in fieldnames:
                fieldnames.append(str(key))
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or ["empty"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str | Path, result: Mapping[str, object]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    serializable = {key: value for key, value in result.items() if not str(key).startswith("_")}
    output.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def write_contact_sheet(path: str | Path, frames: Sequence[object]) -> None:
    if not frames:
        return
    from PIL import Image

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(frame).convert("RGB") for frame in frames]
    width, height = images[0].size
    sheet = Image.new("RGB", (width * len(images), height), "white")
    for index, image in enumerate(images):
        sheet.paste(image, (index * width, 0))
    sheet.save(output)


def write_presenter_html(path: str | Path, result: Mapping[str, object]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = result.get("summary", {})
    rows = result.get("room_aggregate_windows") or result.get("windows", [])
    assert isinstance(summary, Mapping)
    assert isinstance(rows, Sequence)
    cards = "\n".join(_timeline_row_html(row) for row in rows)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Audience Feedback Prototype</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; background: #f6f7f9; color: #17202a; }}
    header {{ background: #101820; color: white; padding: 24px; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 20px; }}
    .hero {{ display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }}
    .card {{ background: white; border: 1px solid #dde2e8; border-radius: 8px; padding: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
    .message {{ font-size: 1.4rem; font-weight: 700; }}
    table {{ width: 100%; border-collapse: collapse; background: white; }}
    th, td {{ padding: 10px; border-bottom: 1px solid #e5e8ec; text-align: left; font-size: 0.92rem; }}
    .show_feedback {{ color: #0b6b3a; font-weight: 700; }}
    .observe_more {{ color: #8a5a00; font-weight: 700; }}
    .no_strong_signal {{ color: #68707a; font-weight: 700; }}
  </style>
</head>
<body>
  <header>
    <h1>Audience Feedback Prototype</h1>
    <div>{Path(str(result.get("video_path", ""))).name}</div>
  </header>
  <main>
    <section class="hero">
      <div class="card"><div>Primary Feedback</div><div class="message">{summary.get("primary_feedback", "")}</div></div>
      <div class="card"><div>Presenter Message</div><div class="message">{summary.get("primary_message", "")}</div></div>
      <div class="card"><div>Shown Windows</div><div class="message">{summary.get("shown_windows", 0)} / {summary.get("windows", 0)}</div></div>
      <div class="card"><div>Average Faces</div><div class="message">{summary.get("average_faces", 0)}</div></div>
    </section>
    <h2>Timeline</h2>
    <table>
      <thead><tr><th>Time</th><th>Faces</th><th>Feedback</th><th>Confidence</th><th>Status</th><th>Message</th></tr></thead>
      <tbody>{cards}</tbody>
    </table>
  </main>
</body>
</html>
"""
    output.write_text(html, encoding="utf-8")


def _timeline_row_html(row: Mapping[str, object]) -> str:
    status = str(row.get("policy_status", ""))
    return (
        "<tr>"
        f"<td>{float(row.get('start_seconds', 0.0)):.1f}-{float(row.get('end_seconds', 0.0)):.1f}s</td>"
        f"<td>{float(row.get('average_faces', 0.0)):.2f}</td>"
        f"<td>{row.get('feedback_3class', '')}</td>"
        f"<td>{float(row.get('confidence', 0.0)):.3f}</td>"
        f"<td class=\"{status}\">{status}</td>"
        f"<td>{row.get('policy_message', '')}</td>"
        "</tr>"
    )


def capture_camera_to_file(
    camera_index: int,
    duration_seconds: float,
    output_path: str | Path | None = None,
    fps: float = 15.0,
) -> Path:
    """Record a short camera segment to a local video file for analysis."""
    import time

    import cv2

    prepare_opencv(cv2)
    output = Path(output_path) if output_path else Path(tempfile.gettempdir()) / "tavc_audience_capture.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(int(camera_index))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}.")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open camera output writer: {output}")
    deadline = time.monotonic() + float(duration_seconds)
    while time.monotonic() < deadline:
        ok, frame = capture.read()
        if ok:
            writer.write(frame)
        time.sleep(max(0.0, 1.0 / max(float(fps), 1.0)))
    writer.release()
    capture.release()
    return output
