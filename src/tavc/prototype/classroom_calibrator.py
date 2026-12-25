"""Local calibration layer for classroom feedback app predictions."""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np

from tavc.app.guided_modes import guided_training_label
from tavc.evaluation.cmose_feedback import feedback_message
from tavc.evaluation.confidence_policy import POLICY_NO_SIGNAL, POLICY_OBSERVE, POLICY_SHOW
from tavc.prototype.deepface_schema import DEEPFACE_NUMERIC_FEATURES


LABELS_3CLASS = ["low_re_engage", "confused", "engaged", "highly_engaged"]
DEFAULT_CALIBRATOR_PATH = Path("results/classroom_feedback_calibrator/classroom_feedback_calibrator.joblib")

BASE_FEATURES = [
    "prob_0",
    "prob_1",
    "prob_2",
    "prob_3",
    "confidence",
    "calibrated_confidence",
    "detection_rate",
    "average_faces",
    "current_faces",
    "max_faces",
    "brightness",
    "sharpness",
    "heuristic_score",
    "heuristic_forwardness",
    "heuristic_stability",
    "heuristic_visual_quality",
    "heuristic_smile",
    "heuristic_frown",
    "heuristic_brow_down",
    "heuristic_eye_squint",
    "heuristic_eye_closed",
    "heuristic_mouth_open",
    "heuristic_expression",
    "heuristic_pose_motion",
    "heuristic_head_pitch",
    "heuristic_head_yaw",
    "heuristic_head_tilt",
]

DERIVED_FEATURES = [
    "low_prob",
    "engaged_prob",
    "high_prob",
    "expected_engagement",
    "positive_cue",
    "concern_cue",
    "blank_cue",
    "neutral_attentive_cue",
    "visibility_cue",
    "motion_cue",
    "subtle_confusion_cue",
]

FEATURE_NAMES = [*BASE_FEATURES, *DERIVED_FEATURES]
FEATURE_NAMES = [*FEATURE_NAMES, *DEEPFACE_NUMERIC_FEATURES]


def numeric(row: Mapping[str, object], key: str) -> float:
    """Read a numeric value from a CSV/model row."""
    try:
        value = row.get(key, 0.0)
        if value is None or str(value) == "":
            return 0.0
        return float(value)
    except Exception:
        return 0.0


def feature_values(row: Mapping[str, object]) -> dict[str, float]:
    """Return all known calibrator features by name for one model window."""
    values = {name: numeric(row, name) for name in BASE_FEATURES}
    prob_0 = values["prob_0"]
    prob_1 = values["prob_1"]
    prob_2 = values["prob_2"]
    prob_3 = values["prob_3"]
    detection = values["detection_rate"]
    average_faces = values["average_faces"]
    forwardness = values["heuristic_forwardness"]
    stability = values["heuristic_stability"]
    smile = values["heuristic_smile"]
    frown = values["heuristic_frown"]
    brow_down = values["heuristic_brow_down"]
    eye_squint = values["heuristic_eye_squint"]
    eye_closed = values["heuristic_eye_closed"]
    mouth_open = values["heuristic_mouth_open"]
    expression = values["heuristic_expression"]
    pose_motion = values["heuristic_pose_motion"]
    head_tilt = values["heuristic_head_tilt"]
    derived = {
        "low_prob": prob_0 + prob_1,
        "engaged_prob": prob_2,
        "high_prob": prob_3,
        "expected_engagement": prob_1 + 2.0 * prob_2 + 3.0 * prob_3,
        "positive_cue": smile + 0.25 * max(expression - 0.25, 0.0),
        "concern_cue": max(frown, brow_down) + 0.25 * eye_closed + 0.20 * max(0.70 - forwardness, 0.0),
        "blank_cue": max(0.0, 0.04 - smile) + max(0.0, stability - 0.82) + max(0.0, 0.025 - pose_motion),
        "neutral_attentive_cue": min(detection, average_faces, forwardness, stability),
        "visibility_cue": min(detection, average_faces),
        "motion_cue": pose_motion + abs(forwardness - 0.70) + 0.2 * mouth_open,
        "subtle_confusion_cue": (
            max(0.0, eye_squint - 0.15)
            + 4.0 * max(0.0, frown - 0.004)
            + 1.5 * max(0.0, pose_motion - 0.012)
            + (0.20 if 0.012 <= head_tilt <= 0.35 else 0.0)
        ),
    }
    output = {**values, **derived}
    for name in DEEPFACE_NUMERIC_FEATURES:
        output[name] = numeric(row, name)
    return output


def feature_row(row: Mapping[str, object], feature_names: Sequence[str] | None = None) -> list[float]:
    """Return the fixed calibrator feature vector for one model window."""
    values = feature_values(row)
    names = list(feature_names or FEATURE_NAMES)
    return [float(values.get(name, numeric(row, name))) for name in names]


def feature_matrix(rows: Sequence[Mapping[str, object]], feature_names: Sequence[str] | None = None) -> np.ndarray:
    """Return an ``N x D`` numpy matrix for calibrator inference/training."""
    return np.asarray([feature_row(row, feature_names=feature_names) for row in rows], dtype="float32")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def read_json(path: Path) -> dict[str, object]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def normalize_collected_label(raw_label: str, recording_mode: Mapping[str, object], notes: str = "") -> str:
    """Normalize stored app labels into the current four-state feedback schema."""
    label = str(raw_label or "")
    mode_id = str(recording_mode.get("id", "") or "")
    note_text = str(notes or "")
    legacy_guided_confused = (
        label == "low_re_engage"
        and mode_id == "confused"
        and "guided_mode=confused" in note_text
    )
    if legacy_guided_confused:
        return "confused"
    return label


def collect_labeled_windows(session_root: str | Path, include_guided_unreviewed: bool = False) -> list[dict[str, object]]:
    """Collect joined app model windows and human labels from local sessions."""
    root = Path(session_root)
    rows: list[dict[str, object]] = []
    if not root.exists():
        return rows
    for session_dir in sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("_")):
        model_rows = read_csv(session_dir / "model_windows.csv")
        label_rows = read_csv(session_dir / "human_labels.csv")
        if not model_rows:
            continue
        state = read_json(session_dir / "session.json")
        participant = read_json(session_dir / "participant.json")
        if not participant:
            raw_participant = state.get("participant", {})
            participant = raw_participant if isinstance(raw_participant, dict) else {}
        participant_id = str(participant.get("auto_participant_id", "unknown") or "unknown")
        raw_mode = state.get("recording_mode", {})
        recording_mode = raw_mode if isinstance(raw_mode, dict) else {}
        models = {
            int(row["window_index"]): row
            for row in model_rows
            if str(row.get("window_index", "")).strip()
        }
        deepface_rows = {
            int(row["window_index"]): row
            for row in read_csv(session_dir / "deepface_emotions.csv")
            if str(row.get("window_index", "")).strip()
        }
        using_guided_rows = False
        if not label_rows and include_guided_unreviewed:
            guided_label = guided_training_label(recording_mode)
            if guided_label:
                using_guided_rows = True
                label_rows = [
                    {"window_index": str(row["window_index"]), "label": guided_label, "notes": "guided_unreviewed"}
                    for row in model_rows
                    if str(row.get("window_index", "")).strip()
                ]
        for label in label_rows:
            try:
                index = int(label["window_index"])
            except Exception:
                continue
            model = models.get(index)
            if not model:
                continue
            human = normalize_collected_label(
                str(label.get("label", "")),
                recording_mode,
                str(label.get("notes", "")),
            )
            if human not in LABELS_3CLASS:
                continue
            combined_model = {**model, **deepface_rows.get(index, {})}
            rows.append(
                {
                    **combined_model,
                    "human_label": human,
                    "session_id": session_dir.name,
                    "participant_id": participant_id,
                    "label_notes": label.get("notes", ""),
                    "label_source": "guided_unreviewed" if using_guided_rows else "human",
                    "recording_mode": recording_mode.get("id", ""),
                }
            )
    return rows


@lru_cache(maxsize=8)
def _load_calibrator_bundle(
    resolved_path: str,
    modified_ns: int,
    size_bytes: int,
) -> dict[str, object]:
    """Deserialize one immutable calibrator artifact fingerprint."""

    del modified_ns, size_bytes
    calibrator_path = Path(resolved_path)
    bundle = joblib.load(calibrator_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"Invalid classroom calibrator artifact: {calibrator_path}")
    return bundle


def load_calibrator(path: str | Path | None = DEFAULT_CALIBRATOR_PATH) -> dict[str, object] | None:
    """Load and cache a saved calibrator, reloading when its file changes."""
    if not path:
        return None
    calibrator_path = Path(path).expanduser().resolve()
    try:
        stat = calibrator_path.stat()
    except OSError:
        return None
    if stat.st_size == 0:
        return None
    return _load_calibrator_bundle(
        str(calibrator_path),
        int(stat.st_mtime_ns),
        int(stat.st_size),
    )


def feedback_binary(label: str) -> str:
    """Return the legacy binary feedback for old reports."""
    return "re_engage" if label == "low_re_engage" else "continue"


def feedback_action(label: str) -> str:
    """Return the presenter action represented by a feedback state."""
    if label == "low_re_engage":
        return "re_engage"
    if label == "confused":
        return "clarify"
    if label == "highly_engaged":
        return "deepen"
    return "continue"


def visible_lookaway_low_signal(row: Mapping[str, object]) -> bool:
    """Return whether posture/gaze looks away enough to block a confusion label."""
    detection = numeric(row, "detection_rate")
    average_faces = numeric(row, "average_faces") or detection
    if detection < 0.65 or average_faces < 0.55:
        return False
    smile = numeric(row, "heuristic_smile")
    forwardness = numeric(row, "heuristic_forwardness")
    stability = numeric(row, "heuristic_stability")
    eye_closed = numeric(row, "heuristic_eye_closed")
    pose_motion = numeric(row, "heuristic_pose_motion")
    head_pitch = numeric(row, "heuristic_head_pitch")
    head_yaw = numeric(row, "heuristic_head_yaw")
    mouth_open = numeric(row, "heuristic_mouth_open")
    return bool(
        smile < 0.08
        and (
            forwardness <= 0.46
            or (forwardness <= 0.54 and (stability <= 0.68 or pose_motion >= 0.04 or eye_closed >= 0.36))
            or (forwardness <= 0.58 and (head_yaw >= 0.30 or head_pitch >= 0.30))
            or (mouth_open >= 0.52 and forwardness < 0.60)
        )
    )


def attentive_confusion_signal(row: Mapping[str, object]) -> bool:
    """Return whether the visible face is attentive enough for a confused action."""
    detection = numeric(row, "detection_rate")
    average_faces = numeric(row, "average_faces") or detection
    return bool(
        detection >= 0.65
        and average_faces >= 0.55
        and numeric(row, "heuristic_forwardness") >= 0.60
        and numeric(row, "heuristic_stability") >= 0.55
        and numeric(row, "heuristic_eye_closed") <= 0.62
        and numeric(row, "heuristic_mouth_open") <= 0.48
        and not visible_lookaway_low_signal(row)
    )


def predict_calibrated_rows(
    rows: Sequence[Mapping[str, object]],
    bundle: Mapping[str, object],
) -> list[dict[str, object]]:
    """Apply one batched model call while preserving row-level policy logic."""

    if not rows:
        return []
    model = bundle["model"]
    label_order = list(bundle.get("label_order", LABELS_3CLASS))
    feature_names = list(bundle.get("feature_names", FEATURE_NAMES))
    x = feature_matrix(rows, feature_names=feature_names)
    probability_rows = np.asarray(model.predict_proba(x), dtype="float64")
    if probability_rows.ndim != 2 or probability_rows.shape[0] != len(rows):
        raise ValueError("Calibrator predict_proba returned an invalid batch shape")
    classes = [str(value) for value in getattr(model, "classes_", label_order)]
    return [
        _prediction_from_calibrator_probabilities(row, bundle, probabilities, classes)
        for row, probabilities in zip(rows, probability_rows)
    ]


def predict_calibrated_row(row: Mapping[str, object], bundle: Mapping[str, object]) -> dict[str, object]:
    """Return one row updated with local calibrator prediction and policy."""

    return predict_calibrated_rows([row], bundle)[0]


def _prediction_from_calibrator_probabilities(
    row: Mapping[str, object],
    bundle: Mapping[str, object],
    probabilities: Sequence[float],
    classes: Sequence[str],
) -> dict[str, object]:
    label_order = list(bundle.get("label_order", LABELS_3CLASS))
    confidence_thresholds = dict(bundle.get("confidence_thresholds", {}))
    probability_by_label = {label: 0.0 for label in label_order}
    for cls, probability in zip(classes, probabilities):
        probability_by_label[str(cls)] = float(probability)
    pred = max(label_order, key=lambda label: probability_by_label.get(label, 0.0))
    confidence = float(probability_by_label.get(pred, 0.0))
    show_threshold = float(confidence_thresholds.get(pred, 0.58))
    strong_low_threshold = float(bundle.get("strong_low_threshold", 0.72))
    observe_threshold = float(bundle.get("observe_threshold", 0.42))
    output = dict(row)
    for label in label_order:
        output[f"calibrator_prob_{label}"] = round(probability_by_label.get(label, 0.0), 8)
    output.update(
        {
            "calibrator_feedback_3class": pred,
            "calibrator_confidence": round(confidence, 8),
            "calibrator_show_threshold": show_threshold,
            "scoring_mode": "heuristic_calibrated",
        }
    )
    base_feedback = str(row.get("feedback_3class", "engaged"))
    base_message = str(row.get("presenter_message", feedback_message(base_feedback)))
    base_concern_show = (
        base_feedback in {"low_re_engage", "confused"}
        and str(row.get("policy_status", "")) == POLICY_SHOW
        and str(row.get("runtime_quality_status", ""))
        in {
            "behavior_concern",
            "behavior_confusion",
            "sustained_low_evidence",
            "sustained_blank_or_confused",
            "sustained_confusion",
        }
    )
    if base_concern_show and pred != base_feedback:
        output.update(
            {
                "calibrator_candidate_feedback_3class": pred,
                "feedback_3class": base_feedback,
                "feedback_binary": feedback_binary(base_feedback),
                "feedback_action": feedback_action(base_feedback),
                "presenter_message": base_message,
                "policy_status": POLICY_SHOW,
                "policy_message": base_message,
                "confidence": round(max(confidence, float(row.get("confidence", 0.0) or 0.0)), 8),
                "runtime_quality_status": "calibrated_preserved_behavior_concern",
                "runtime_quality_reason": "visible behavior concern preserved over local calibrator positive prediction",
            }
        )
        return output
    low_candidate_showable = pred == "low_re_engage" and (
        confidence >= strong_low_threshold or (base_concern_show and confidence >= observe_threshold)
    )
    low_candidate_is_not_ready = pred == "low_re_engage" and not low_candidate_showable
    if low_candidate_is_not_ready:
        status = POLICY_OBSERVE if confidence >= observe_threshold else POLICY_NO_SIGNAL
        message = (
            "Possible low-engagement cues are visible, but not strong enough to advise re-engagement yet."
            if status == POLICY_OBSERVE
            else "No reliable engagement signal yet."
        )
        output.update(
            {
                "calibrator_candidate_feedback_3class": pred,
                "feedback_3class": base_feedback if base_feedback in label_order else "engaged",
                "feedback_binary": feedback_binary(base_feedback),
                "feedback_action": feedback_action(base_feedback),
                "presenter_message": base_message,
                "policy_status": status,
                "policy_message": message,
                "confidence": round(confidence, 8),
                "runtime_quality_status": "calibrated_observe_low_candidate",
                "runtime_quality_reason": "local calibrator low candidate below show threshold",
            }
        )
        return output
    if pred == "low_re_engage" and low_candidate_showable:
        output.update(
            {
                "feedback_3class": pred,
                "feedback_binary": "re_engage",
                "feedback_action": "re_engage",
                "presenter_message": feedback_message(pred),
                "policy_status": POLICY_SHOW,
                "policy_message": feedback_message(pred),
                "confidence": round(confidence, 8),
                "runtime_quality_status": "calibrated_low_agree" if base_concern_show else "calibrated_strong_low",
                "runtime_quality_reason": (
                    "local calibrator agrees with visible concern signal"
                    if base_concern_show
                    else "local calibrator low confidence clears strong threshold"
                ),
            }
        )
        return output
    if pred == "confused" and confidence >= show_threshold and visible_lookaway_low_signal(output):
        output.update(
            {
                "calibrator_candidate_feedback_3class": pred,
                "feedback_3class": "low_re_engage",
                "feedback_binary": "re_engage",
                "feedback_action": "re_engage",
                "presenter_message": feedback_message("low_re_engage"),
                "policy_status": POLICY_SHOW,
                "policy_message": feedback_message("low_re_engage"),
                "confidence": round(confidence, 8),
                "runtime_quality_status": "calibrated_lookaway_reengage",
                "runtime_quality_reason": "confusion candidate blocked because gaze/posture indicates looking away",
            }
        )
        return output
    if pred == "confused" and confidence >= show_threshold and not attentive_confusion_signal(output):
        output.update(
            {
                "calibrator_candidate_feedback_3class": pred,
                "feedback_3class": base_feedback if base_feedback in label_order else "engaged",
                "feedback_binary": feedback_binary(base_feedback),
                "feedback_action": feedback_action(base_feedback),
                "presenter_message": base_message,
                "policy_status": POLICY_OBSERVE,
                "policy_message": "Possible confusion cues are visible, but attention direction is unclear. Observe another moment.",
                "confidence": round(confidence, 8),
                "runtime_quality_status": "calibrated_observe_confused_candidate",
                "runtime_quality_reason": "confusion candidate did not clear attentive-face guard",
            }
        )
        return output
    if pred == "confused" and confidence >= show_threshold:
        output.update(
            {
                "feedback_3class": pred,
                "feedback_binary": "continue",
                "feedback_action": "clarify",
                "presenter_message": feedback_message(pred),
                "policy_status": POLICY_SHOW,
                "policy_message": feedback_message(pred),
                "confidence": round(confidence, 8),
                "runtime_quality_status": "calibrated_confused",
                "runtime_quality_reason": "local calibrator indicates confusion rather than low engagement",
            }
        )
        return output
    base_positive_show = (
        pred == base_feedback
        and pred in {"engaged", "highly_engaged"}
        and str(row.get("policy_status", "")) == POLICY_SHOW
        and confidence >= 0.48
    )
    if base_positive_show:
        output.update(
            {
                "feedback_3class": pred,
                "feedback_binary": "continue",
                "feedback_action": feedback_action(pred),
                "presenter_message": feedback_message(pred),
                "policy_status": POLICY_SHOW,
                "policy_message": feedback_message(pred),
                "confidence": round(confidence, 8),
                "runtime_quality_status": "calibrated_agree",
                "runtime_quality_reason": "local calibrator agrees with base visible-engagement signal",
            }
        )
        return output
    if confidence >= show_threshold:
        status = POLICY_SHOW
        message = feedback_message(pred)
    elif confidence >= observe_threshold:
        status = POLICY_OBSERVE
        message = "Engagement signal is uncertain. Observe another few seconds before acting."
    else:
        status = POLICY_NO_SIGNAL
        message = "No reliable engagement signal yet."
    output.update(
        {
            "feedback_3class": pred,
            "feedback_binary": feedback_binary(pred),
            "feedback_action": feedback_action(pred),
            "presenter_message": feedback_message(pred),
            "policy_status": status,
            "policy_message": message,
            "confidence": round(confidence, 8),
            "runtime_quality_status": "calibrated",
            "runtime_quality_reason": "local classroom calibrator",
        }
    )
    return output


def write_csv(path: str | Path, rows: Sequence[Mapping[str, object]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(str(key))
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or ["empty"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
