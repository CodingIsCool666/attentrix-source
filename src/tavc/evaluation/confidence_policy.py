"""Confidence policies for prototype feedback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

from tavc.evaluation.cmose_feedback import feedback_fields_from_prediction_row


POLICY_SHOW = "show_feedback"
POLICY_OBSERVE = "observe_more"
POLICY_NO_SIGNAL = "no_strong_signal"

OBSERVE_MESSAGE = "Engagement signal is uncertain. Observe another few seconds before acting."
NO_SIGNAL_MESSAGE = "No reliable engagement signal yet."


@dataclass(frozen=True)
class ConfidencePolicy:
    """Threshold policy for showing prototype feedback."""

    show_threshold: float = 0.75
    observe_threshold: float = 0.55
    metric: str = "3class_low_mid_high"
    min_show_accuracy: float = 0.80
    state_thresholds: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.observe_threshold <= self.show_threshold <= 1.0:
            raise ValueError("Expected 0 <= observe_threshold <= show_threshold <= 1.")
        if self.state_thresholds:
            for state, threshold in self.state_thresholds.items():
                if not 0.0 <= float(threshold) <= 1.0:
                    raise ValueError(f"Invalid threshold for state {state!r}: {threshold}")


def calibrated_confidence(row: Mapping[str, object]) -> float:
    if "calibrated_confidence" in row and str(row["calibrated_confidence"]) != "":
        return float(row["calibrated_confidence"])
    return max(float(row[f"prob_{index}"]) for index in range(4))


def apply_confidence_policy(row: Mapping[str, object], policy: ConfidencePolicy) -> dict[str, object]:
    """Return policy status and user-facing message for one prediction row."""
    feedback = feedback_fields_from_prediction_row(row)
    confidence = calibrated_confidence(row)
    feedback_state = str(feedback["feedback_3class"])
    show_threshold = (
        float(policy.state_thresholds[feedback_state])
        if policy.state_thresholds and feedback_state in policy.state_thresholds
        else policy.show_threshold
    )
    if confidence >= show_threshold:
        status = POLICY_SHOW
        message = str(feedback["presenter_message"])
    elif confidence >= policy.observe_threshold:
        status = POLICY_OBSERVE
        message = OBSERVE_MESSAGE
    else:
        status = POLICY_NO_SIGNAL
        message = NO_SIGNAL_MESSAGE
    return {
        **feedback,
        "confidence": confidence,
        "policy_status": status,
        "policy_message": message,
        "show_threshold": show_threshold,
        "observe_threshold": policy.observe_threshold,
    }


def enrich_rows_with_policy(
    rows: Sequence[Mapping[str, object]],
    policy: ConfidencePolicy,
) -> list[dict[str, object]]:
    output = []
    for row in rows:
        enriched = {str(key): value for key, value in row.items()}
        enriched.update(apply_confidence_policy(row, policy))
        output.append(enriched)
    return output


def policy_to_dict(policy: ConfidencePolicy) -> dict[str, object]:
    return asdict(policy)
