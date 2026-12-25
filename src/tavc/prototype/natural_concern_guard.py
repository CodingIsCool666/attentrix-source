"""Reversible product guard for weak concern predictions in natural video."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

from tavc.evaluation.confidence_policy import POLICY_NO_SIGNAL, POLICY_OBSERVE, POLICY_SHOW


DEFAULT_NATURAL_CONCERN_GUARD = Path(
    "configs/classroom_engaged_first_policy_v6_head_pose_corroboration.json"
)
CONCERN_STATES = {"low_re_engage", "confused"}


@dataclass(frozen=True)
class NaturalConcernGuardPolicy:
    """Thresholds selected on natural specificity and controlled recall."""

    name: str = "classroom_engaged_first_policy_v6_head_pose_corroboration"
    version: int = 6
    enabled: bool = False
    low_probability_threshold: float = 0.45
    low_forwardness_threshold: float = 0.68
    low_frown_threshold: float = 0.01
    low_brow_down_threshold: float = 0.025
    low_pose_motion_threshold: float = 0.04
    low_motion_forwardness_max: float = 0.88
    low_stability_threshold: float = 0.55
    low_stability_forwardness_max: float = 0.85
    confused_probability_threshold: float = 0.50
    confused_brow_down_threshold: float = 0.015
    confused_frown_threshold: float = 0.006
    confused_squint_threshold: float = 0.30
    confused_pose_motion_threshold: float = 0.02
    confused_forwardness_threshold: float = 0.65
    confused_head_tilt_threshold: float = 0.35
    attentive_recovery_enabled: bool = True
    attentive_low_forwardness_min: float = 0.72
    attentive_low_stability_min: float = 0.90
    attentive_low_pose_motion_max: float = 0.012
    attentive_low_frown_max: float = 0.007
    attentive_low_brow_down_max: float = 0.035
    attentive_low_probability_max: float = 0.66
    attentive_confused_forwardness_min: float = 0.82
    attentive_confused_stability_min: float = 0.82
    attentive_confused_pose_motion_max: float = 0.02
    attentive_confused_probability_max: float = 0.30
    strict_concern_mode: bool = True
    strict_low_probability_threshold: float = 0.70
    strict_confused_probability_threshold: float = 0.65
    blank_low_probability_threshold: float = 0.50
    blank_min_streak: int = 3
    blank_stability_max: float = 0.88
    blank_motion_threshold: float = 0.15
    blank_motion_stability_max: float = 0.30
    engaged_first_enabled: bool = True
    weak_concern_resolution: str = "engaged"
    high_confusion_override_enabled: bool = True
    high_confusion_override_probability_threshold: float = 0.75
    head_away_override_enabled: bool = True
    head_away_forwardness_max: float = 0.52
    head_away_low_probability_min: float = 0.20
    head_away_requires_persistence: bool = True
    head_away_min_consecutive: int = 2
    head_away_immediate_forwardness_max: float = 0.32
    head_away_requires_corroboration: bool = True
    head_away_side_yaw_min: float = 0.045
    head_away_down_pitch_min: float = 0.035
    head_away_strong_probability_min: float = 0.75
    head_away_strong_probability_forwardness_max: float = 0.46

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> "NaturalConcernGuardPolicy":
        source = data.get("policy", data)
        if not isinstance(source, Mapping):
            raise ValueError("Natural concern guard must contain a policy mapping.")
        values: dict[str, object] = {}
        for field_name, field in cls.__dataclass_fields__.items():  # type: ignore[attr-defined]
            if field_name not in source:
                continue
            value = source[field_name]
            default = field.default
            if isinstance(default, bool):
                values[field_name] = (
                    str(value).strip().lower() in {"1", "true", "yes", "on"}
                    if isinstance(value, str)
                    else bool(value)
                )
            elif isinstance(default, int):
                values[field_name] = int(value)
            elif isinstance(default, float):
                values[field_name] = float(value)
            else:
                values[field_name] = str(value)
        if int(source.get("version", 1) or 1) < 2 and "attentive_recovery_enabled" not in source:
            values["attentive_recovery_enabled"] = False
        if int(source.get("version", 1) or 1) < 3:
            if "strict_concern_mode" not in source:
                values["strict_concern_mode"] = False
            if "engaged_first_enabled" not in source:
                values["engaged_first_enabled"] = False
            if "weak_concern_resolution" not in source:
                values["weak_concern_resolution"] = "observe"
        if int(source.get("version", 1) or 1) < 4:
            if "high_confusion_override_enabled" not in source:
                values["high_confusion_override_enabled"] = False
            if "head_away_override_enabled" not in source:
                values["head_away_override_enabled"] = False
        if int(source.get("version", 1) or 1) < 5 and "head_away_requires_persistence" not in source:
            values["head_away_requires_persistence"] = False
        if int(source.get("version", 1) or 1) < 6 and "head_away_requires_corroboration" not in source:
            values["head_away_requires_corroboration"] = False
        return cls(**values)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_natural_concern_guard(
    path: str | Path | None = DEFAULT_NATURAL_CONCERN_GUARD,
) -> NaturalConcernGuardPolicy:
    """Load the optional policy; a missing artifact leaves behavior unchanged."""

    if path is None:
        return NaturalConcernGuardPolicy(enabled=False)
    policy_path = Path(path)
    if not policy_path.exists() or not policy_path.stat().st_size:
        return NaturalConcernGuardPolicy(enabled=False)
    data = json.loads(policy_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Invalid natural concern guard: {policy_path}")
    return NaturalConcernGuardPolicy.from_mapping(data)


def concern_is_confirmed(
    row: Mapping[str, object],
    policy: NaturalConcernGuardPolicy,
) -> bool:
    """Return whether a concern prediction has enough observable evidence."""

    predicted = str(row.get("feedback_3class", ""))
    if predicted not in CONCERN_STATES:
        return True
    if str(row.get("policy_status", "")) == POLICY_NO_SIGNAL:
        return False

    forwardness = _value(row, "heuristic_forwardness")
    stability = _value(row, "heuristic_stability")
    pose_motion = _value(row, "heuristic_pose_motion")
    frown = _value(row, "heuristic_frown")
    brow_down = _value(row, "heuristic_brow_down")
    eye_squint = _value(row, "heuristic_eye_squint")
    head_tilt = _value(row, "heuristic_head_tilt")
    pose_reliable = _pose_evidence_is_reliable(row)

    low_visual_evidence = (
        frown >= policy.low_frown_threshold
        or brow_down >= policy.low_brow_down_threshold
        or (
            pose_reliable
            and (
                forwardness <= policy.low_forwardness_threshold
                or (
                    pose_motion >= policy.low_pose_motion_threshold
                    and forwardness <= policy.low_motion_forwardness_max
                )
                or (
                    stability <= policy.low_stability_threshold
                    and forwardness <= policy.low_stability_forwardness_max
                )
            )
        )
    )
    confusion_visual_evidence = (
        brow_down >= policy.confused_brow_down_threshold
        or (
            frown >= policy.confused_frown_threshold
            and (not pose_reliable or forwardness <= 0.86)
        )
        or (
            eye_squint >= policy.confused_squint_threshold
            and (
                brow_down >= 0.01
                or frown >= policy.confused_frown_threshold
                or (pose_reliable and (pose_motion >= 0.018 or head_tilt >= 0.35))
            )
        )
        or (
            pose_reliable
            and (
                (pose_motion >= policy.confused_pose_motion_threshold and forwardness <= 0.88)
                or forwardness <= policy.confused_forwardness_threshold
                or head_tilt >= policy.confused_head_tilt_threshold
            )
        )
    )
    calibrated_confusion = str(row.get("runtime_quality_status", "")) == "calibrated_confused"
    if policy.strict_concern_mode:
        if predicted == "low_re_engage":
            # Tiny gallery faces retain useful expression categories, but a
            # frown alone cannot establish where attention is directed.
            if not pose_reliable:
                return False
            if strong_head_away_evidence(row, policy):
                return True
            low_probability = _value(row, "calibrator_prob_low_re_engage")
            sustained_blank = str(row.get("runtime_quality_status", "")) == "sustained_blank_or_confused"
            blank_evidence = pose_reliable and sustained_blank and low_probability >= policy.blank_low_probability_threshold and (
                (
                    _value(row, "low_evidence_streak") >= policy.blank_min_streak
                    and stability <= policy.blank_stability_max
                )
                or (
                    pose_motion >= policy.blank_motion_threshold
                    and stability <= policy.blank_motion_stability_max
                )
            )
            return bool(
                (
                    low_probability >= policy.strict_low_probability_threshold
                    and low_visual_evidence
                )
                or blank_evidence
            )
        if policy.high_confusion_override_enabled:
            return bool(
                _value(row, "calibrator_prob_confused")
                >= policy.strict_confused_probability_threshold
                and confusion_visual_evidence
            )
        return bool(
            _value(row, "calibrator_prob_confused")
            >= policy.strict_confused_probability_threshold
            and calibrated_confusion
            and confusion_visual_evidence
        )

    if predicted == "low_re_engage":
        if not pose_reliable:
            return False
        return bool(
            _value(row, "calibrator_prob_low_re_engage")
            >= policy.low_probability_threshold
            and low_visual_evidence
        )

    confusion_probability_passes = (
        _value(row, "calibrator_prob_confused")
        >= policy.confused_probability_threshold
    )
    low_like_confusion = low_visual_evidence and (
        brow_down >= 0.04
        or (pose_reliable and (forwardness <= 0.68 or pose_motion >= 0.04))
    )
    return bool(
        (confusion_probability_passes and (calibrated_confusion or confusion_visual_evidence))
        or low_like_confusion
    )


def strong_head_away_evidence(
    row: Mapping[str, object],
    policy: NaturalConcernGuardPolicy,
) -> bool:
    """Return whether face orientation strongly supports checked-out feedback."""

    if not head_away_candidate_evidence(row, policy):
        return False
    if not policy.head_away_requires_persistence:
        return True
    return bool(
        _value(row, "heuristic_forwardness")
        <= policy.head_away_immediate_forwardness_max
        or _value(row, "head_away_evidence_streak")
        >= policy.head_away_min_consecutive
    )


def head_away_candidate_evidence(
    row: Mapping[str, object],
    policy: NaturalConcernGuardPolicy,
) -> bool:
    """Return whether this sample should advance head-away confirmation."""

    if not _pose_evidence_is_reliable(row):
        return False
    base_candidate = bool(
        policy.head_away_override_enabled
        and str(row.get("policy_status", "")) != POLICY_NO_SIGNAL
        and _value(row, "heuristic_forwardness") <= policy.head_away_forwardness_max
        and _value(row, "calibrator_prob_low_re_engage")
        >= policy.head_away_low_probability_min
    )
    if not base_candidate or not policy.head_away_requires_corroboration:
        return base_candidate
    forwardness = _value(row, "heuristic_forwardness")
    low_probability = _value(row, "calibrator_prob_low_re_engage")
    return bool(
        forwardness <= policy.head_away_immediate_forwardness_max
        or abs(_value(row, "heuristic_head_yaw")) >= policy.head_away_side_yaw_min
        or abs(_value(row, "heuristic_head_pitch")) >= policy.head_away_down_pitch_min
        or (
            low_probability >= policy.head_away_strong_probability_min
            and forwardness <= policy.head_away_strong_probability_forwardness_max
        )
    )


def high_confusion_evidence(
    row: Mapping[str, object],
    policy: NaturalConcernGuardPolicy,
) -> bool:
    """Return whether confusion probability and visible cues are both strong."""

    if (
        not policy.high_confusion_override_enabled
        or str(row.get("policy_status", "")) == POLICY_NO_SIGNAL
        or _value(row, "calibrator_prob_confused")
        < policy.high_confusion_override_probability_threshold
    ):
        return False
    forwardness = _value(row, "heuristic_forwardness")
    pose_motion = _value(row, "heuristic_pose_motion")
    frown = _value(row, "heuristic_frown")
    brow_down = _value(row, "heuristic_brow_down")
    eye_squint = _value(row, "heuristic_eye_squint")
    head_tilt = _value(row, "heuristic_head_tilt")
    pose_reliable = _pose_evidence_is_reliable(row)
    return bool(
        brow_down >= policy.confused_brow_down_threshold
        or (
            frown >= policy.confused_frown_threshold
            and (not pose_reliable or forwardness <= 0.86)
        )
        or (
            eye_squint >= policy.confused_squint_threshold
            and (
                brow_down >= 0.01
                or frown >= policy.confused_frown_threshold
                or (pose_reliable and (pose_motion >= 0.018 or head_tilt >= 0.35))
            )
        )
        or (
            pose_reliable
            and (
                (pose_motion >= policy.confused_pose_motion_threshold and forwardness <= 0.88)
                or forwardness <= policy.confused_forwardness_threshold
                or head_tilt >= policy.confused_head_tilt_threshold
            )
        )
    )


def apply_natural_concern_guard(
    row: Mapping[str, object],
    policy: NaturalConcernGuardPolicy,
) -> dict[str, object]:
    """Apply a reversible concern decision without changing model artifacts."""

    output = dict(row)
    output["natural_guard_name"] = policy.name
    output["natural_guard_version"] = policy.version
    if not policy.enabled:
        output["natural_guard_decision"] = "disabled"
        return output
    predicted = str(output.get("feedback_3class", ""))
    if predicted not in CONCERN_STATES and strong_head_away_evidence(output, policy):
        output.update(_pre_guard_snapshot(output, predicted))
        message = "Attention appears turned away or head-down. Re-engage this audience member."
        output.update(
            {
                "pred_engagement": "0",
                "pred_engagement_name": "low_re_engage",
                "feedback_3class": "low_re_engage",
                "feedback_binary": "re_engage",
                "feedback_action": "re_engage",
                "confidence": _head_away_confidence(output, policy),
                "policy_status": POLICY_SHOW,
                "policy_message": message,
                "presenter_message": message,
                "runtime_quality_status": "engaged_first_head_away_override",
                "runtime_quality_reason": "strong non-forward face orientation with low-engagement support",
                "natural_guard_decision": "promoted_head_away_concern",
                "natural_guard_reason": "v4 head-away override",
            }
        )
        return output
    if predicted not in CONCERN_STATES and high_confusion_evidence(output, policy):
        output.update(_pre_guard_snapshot(output, predicted))
        message = "Confusion cues are strong. Clarify the point or check understanding."
        output.update(
            {
                "feedback_3class": "confused",
                "feedback_binary": "continue",
                "feedback_action": "clarify",
                "confidence": _value(output, "calibrator_prob_confused"),
                "policy_status": POLICY_SHOW,
                "policy_message": message,
                "presenter_message": message,
                "runtime_quality_status": "engaged_first_high_confusion_override",
                "runtime_quality_reason": "high confusion probability with corroborating expression or pose cues",
                "natural_guard_decision": "promoted_high_confusion",
                "natural_guard_reason": "v4 high-confidence confusion override",
            }
        )
        return output
    if predicted not in CONCERN_STATES:
        if (
            policy.engaged_first_enabled
            and predicted in {"engaged", "highly_engaged"}
            and str(output.get("policy_status", "")) == POLICY_OBSERVE
        ):
            output.update(
                {
                    "pre_guard_feedback_3class": predicted,
                    "pre_guard_policy_status": str(output.get("policy_status", "")),
                    "pre_guard_feedback_action": str(output.get("feedback_action", "")),
                    "pre_guard_policy_message": str(output.get("policy_message", "")),
                    "feedback_3class": "engaged",
                    "feedback_binary": "continue",
                    "feedback_action": "continue",
                    "policy_status": POLICY_SHOW,
                    "policy_message": "No strong concern is visible. Continue at the current pace.",
                    "presenter_message": "No strong concern is visible. Continue at the current pace.",
                    "runtime_quality_status": "engaged_first_default",
                    "runtime_quality_reason": "no high-confidence confusion or low-engagement evidence",
                    "natural_guard_decision": "engaged_first_default",
                    "natural_guard_reason": "engaged-first display policy",
                }
            )
            return output
        output["natural_guard_decision"] = "not_applicable"
        return output

    output.update(
        _pre_guard_snapshot(output, predicted)
    )
    if concern_is_confirmed(output, policy):
        if predicted == "low_re_engage" and strong_head_away_evidence(output, policy):
            message = "Attention appears turned away or head-down. Re-engage this audience member."
            output.update(
                {
                    "confidence": _head_away_confidence(output, policy),
                    "policy_status": POLICY_SHOW,
                    "policy_message": message,
                    "presenter_message": message,
                    "runtime_quality_status": "engaged_first_head_away_override",
                    "runtime_quality_reason": "strong non-forward face orientation with low-engagement support",
                    "natural_guard_decision": "confirmed_head_away_concern",
                    "natural_guard_reason": "v4 head-away override",
                }
            )
            return output
        output["natural_guard_decision"] = "confirmed_concern"
        output["natural_guard_reason"] = "concern probability and observable behavior cues passed"
        return output

    no_signal = str(output.get("policy_status", "")) == POLICY_NO_SIGNAL
    if policy.weak_concern_resolution == "engaged" and not no_signal:
        message = "No high-confidence concern is visible. Continue at the current pace."
        output.update(
            {
                "pred_engagement": "2",
                "pred_engagement_name": "engaged",
                "feedback_3class": "engaged",
                "feedback_binary": "continue",
                "feedback_action": "continue",
                "presenter_message": message,
                "policy_status": POLICY_SHOW,
                "policy_message": message,
                "runtime_quality_status": "engaged_first_default",
                "runtime_quality_reason": "concern confidence did not pass the strict display threshold",
                "natural_guard_decision": "suppressed_to_engaged",
                "natural_guard_reason": "engaged-first high-confidence concern policy",
            }
        )
        return output

    if stable_attentive_evidence(output, policy):
        message = "Visible attention is steady. Continue while monitoring for a clearer change."
        output.update(
            {
                "pred_engagement": "2",
                "pred_engagement_name": "engaged",
                "feedback_3class": "engaged",
                "feedback_binary": "continue",
                "feedback_action": "continue",
                "presenter_message": message,
                "policy_status": POLICY_SHOW,
                "policy_message": message,
                "runtime_quality_status": "natural_guard_stable_attentive",
                "runtime_quality_reason": "weak concern contradicted by stable forward-facing behavior",
                "natural_guard_decision": "recovered_stable_attentive",
                "natural_guard_reason": "balanced stable-attentive recovery",
            }
        )
        return output

    message = (
        "Possible concern is not supported by enough visible behavior yet. "
        "Observe another moment before acting."
    )
    output.update(
        {
            "pred_engagement": "2",
            "pred_engagement_name": "engaged_uncertain",
            "feedback_3class": "engaged",
            "feedback_binary": "continue",
            "feedback_action": "observe_more",
            "presenter_message": message,
            "policy_status": POLICY_NO_SIGNAL if no_signal else POLICY_OBSERVE,
            "policy_message": message,
            "runtime_quality_status": "natural_guard_observe",
            "runtime_quality_reason": "concern prediction lacked corroborating motion, pose, or expression evidence",
            "natural_guard_decision": "suppressed_weak_concern",
            "natural_guard_reason": "natural-video specificity guard",
        }
    )
    return output


def stable_attentive_evidence(
    row: Mapping[str, object],
    policy: NaturalConcernGuardPolicy,
) -> bool:
    """Recognize a stable attentive pattern after a weak concern is rejected."""

    if not policy.attentive_recovery_enabled:
        return False
    if str(row.get("pre_guard_policy_status", row.get("policy_status", ""))) != POLICY_SHOW:
        return False
    predicted = str(row.get("pre_guard_feedback_3class", row.get("feedback_3class", "")))
    pose_reliable = _pose_evidence_is_reliable(row)
    forwardness = _value(row, "heuristic_forwardness") if pose_reliable else 1.0
    stability = _value(row, "heuristic_stability")
    pose_motion = _value(row, "heuristic_pose_motion") if pose_reliable else 0.0
    if predicted == "low_re_engage":
        return bool(
            forwardness >= policy.attentive_low_forwardness_min
            and stability >= policy.attentive_low_stability_min
            and pose_motion <= policy.attentive_low_pose_motion_max
            and _value(row, "heuristic_frown") <= policy.attentive_low_frown_max
            and _value(row, "heuristic_brow_down") <= policy.attentive_low_brow_down_max
            and _value(row, "calibrator_prob_low_re_engage")
            < policy.attentive_low_probability_max
        )
    if predicted == "confused":
        return bool(
            forwardness >= policy.attentive_confused_forwardness_min
            and stability >= policy.attentive_confused_stability_min
            and pose_motion <= policy.attentive_confused_pose_motion_max
            and _value(row, "calibrator_prob_confused")
            < policy.attentive_confused_probability_max
        )
    return False


def apply_natural_concern_guard_rows(
    rows: Sequence[Mapping[str, object]],
    policy: NaturalConcernGuardPolicy,
) -> list[dict[str, object]]:
    streaks: dict[str, int] = {}
    output: list[dict[str, object]] = []
    for row in rows:
        enriched = dict(row)
        person_id = str(enriched.get("audience_member_id", "") or "__single__")
        if "head_away_evidence_streak" not in enriched:
            if head_away_candidate_evidence(enriched, policy):
                streaks[person_id] = streaks.get(person_id, 0) + 1
            else:
                streaks[person_id] = 0
            enriched["head_away_evidence_streak"] = streaks[person_id]
        output.append(apply_natural_concern_guard(enriched, policy))
    return output


def _pre_guard_snapshot(
    row: Mapping[str, object],
    predicted: str,
) -> dict[str, object]:
    return {
        "pre_guard_feedback_3class": predicted,
        "pre_guard_policy_status": str(row.get("policy_status", "")),
        "pre_guard_feedback_action": str(row.get("feedback_action", "")),
        "pre_guard_policy_message": str(row.get("policy_message", "")),
        "pre_guard_runtime_quality_status": str(row.get("runtime_quality_status", "")),
        "pre_guard_runtime_quality_reason": str(row.get("runtime_quality_reason", "")),
    }


def _head_away_confidence(
    row: Mapping[str, object],
    policy: NaturalConcernGuardPolicy,
) -> float:
    forwardness = _value(row, "heuristic_forwardness")
    orientation_strength = max(0.0, min(1.0, (0.60 - forwardness) / 0.40))
    orientation_confidence = 0.70 + (0.25 * orientation_strength)
    return round(
        min(
            0.95,
            max(
                orientation_confidence,
                _value(row, "calibrator_prob_low_re_engage"),
            ),
        ),
        8,
    )


def _value(row: Mapping[str, object], key: str) -> float:
    try:
        return float(row.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _pose_evidence_is_reliable(row: Mapping[str, object]) -> bool:
    value = row.get("pose_evidence_reliable", True)
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)
