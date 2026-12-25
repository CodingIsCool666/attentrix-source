"""Prototype-facing feedback mapping for CMOSE engagement predictions."""

from __future__ import annotations

from typing import Mapping, Sequence


CMOSE_ENGAGEMENT_NAMES = {
    "0": "highly_disengaged",
    "1": "disengaged",
    "2": "engaged",
    "3": "highly_engaged",
}

THREE_CLASS_FEEDBACK = {
    "0": "low_re_engage",
    "1": "low_re_engage",
    "2": "engaged",
    "3": "highly_engaged",
}

BINARY_FEEDBACK = {
    "0": "re_engage",
    "1": "re_engage",
    "2": "continue",
    "3": "continue",
}

PRESENTER_ACTIONS = {
    "low_re_engage": "re_engage",
    "confused": "clarify",
    "engaged": "continue",
    "highly_engaged": "deepen",
}

PRESENTER_MESSAGES = {
    "low_re_engage": "Audience attention looks low. Pause, ask a check-in question, or change pace.",
    "confused": "Audience looks engaged but confused. Clarify the point, slow down, or ask a check-for-understanding question.",
    "engaged": "Audience looks engaged. Continue at the current pace.",
    "highly_engaged": "Audience looks highly engaged. Deepen with a challenge, example, or discussion.",
}


def feedback_message(state: str) -> str:
    """Return a presenter-facing message for a feedback state."""
    return PRESENTER_MESSAGES.get(str(state), "Engagement signal is uncertain. Observe another few seconds before acting.")


def normalize_engagement_level(level: str | int) -> str:
    value = str(int(level))
    if value not in CMOSE_ENGAGEMENT_NAMES:
        raise ValueError(f"Unsupported CMOSE engagement level: {level!r}")
    return value


def three_class_feedback(level: str | int) -> str:
    return THREE_CLASS_FEEDBACK[normalize_engagement_level(level)]


def binary_feedback(level: str | int) -> str:
    return BINARY_FEEDBACK[normalize_engagement_level(level)]


def presenter_message(level: str | int) -> str:
    return feedback_message(three_class_feedback(level))


def expected_engagement_from_probs(probabilities: Sequence[float]) -> float:
    if len(probabilities) != 4:
        raise ValueError("CMOSE engagement probabilities must contain 4 values.")
    return float(sum(index * float(prob) for index, prob in enumerate(probabilities)))


def low_engagement_probability(probabilities: Sequence[float]) -> float:
    if len(probabilities) != 4:
        raise ValueError("CMOSE engagement probabilities must contain 4 values.")
    return float(probabilities[0] + probabilities[1])


def prediction_feedback_summary(probabilities: Sequence[float]) -> dict[str, object]:
    """Convert 4-class probabilities into product-facing feedback fields."""
    if len(probabilities) != 4:
        raise ValueError("CMOSE engagement probabilities must contain 4 values.")
    pred = normalize_engagement_level(max(range(4), key=lambda index: float(probabilities[index])))
    confidence = float(max(probabilities))
    return {
        "pred_engagement": pred,
        "pred_engagement_name": CMOSE_ENGAGEMENT_NAMES[pred],
        "feedback_3class": three_class_feedback(pred),
        "feedback_binary": binary_feedback(pred),
        "feedback_action": PRESENTER_ACTIONS[three_class_feedback(pred)],
        "presenter_message": presenter_message(pred),
        "confidence": confidence,
        "low_engagement_probability": low_engagement_probability(probabilities),
        "expected_engagement": expected_engagement_from_probs(probabilities),
    }


def feedback_fields_from_prediction_row(row: Mapping[str, object]) -> dict[str, object]:
    probabilities = [float(row[f"prob_{index}"]) for index in range(4)]
    return prediction_feedback_summary(probabilities)
