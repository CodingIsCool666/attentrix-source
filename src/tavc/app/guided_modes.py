"""Guided recording modes for classroom feedback data collection."""

from __future__ import annotations

import re
from typing import Mapping


GUIDED_RECORDING_MODES: dict[str, dict[str, str]] = {
    "normal_engaged": {
        "id": "normal_engaged",
        "title": "Following along normally",
        "short_title": "Normal engaged",
        "default_label": "engaged",
        "training_label": "engaged",
        "review_hint": "The participant should look attentive and comfortable, as if following a normal explanation.",
    },
    "highly_engaged": {
        "id": "highly_engaged",
        "title": "Clearly interested",
        "short_title": "Highly engaged",
        "default_label": "highly_engaged",
        "training_label": "highly_engaged",
        "review_hint": "Use for visible interest: leaning in, expressive attention, nodding, or strong focus.",
    },
    "confused": {
        "id": "confused",
        "title": "Confused or needs clarification",
        "short_title": "Confused",
        "default_label": "confused",
        "training_label": "confused",
        "review_hint": "Use when the participant looks puzzled, squints, furrows brows, or seems unsure.",
    },
    "blank_stare": {
        "id": "blank_stare",
        "title": "Blank stare or zoned out",
        "short_title": "Blank stare",
        "default_label": "low_re_engage",
        "training_label": "low_re_engage",
        "review_hint": "Use when the participant faces the screen but looks disengaged or mentally absent.",
    },
    "looking_away": {
        "id": "looking_away",
        "title": "Looking away or distracted",
        "short_title": "Looking away",
        "default_label": "low_re_engage",
        "training_label": "low_re_engage",
        "review_hint": "Use when the participant is visibly turned away, checking something else, or absent from the view.",
    },
    "unclear": {
        "id": "unclear",
        "title": "Unclear or mixed signal",
        "short_title": "Unclear",
        "default_label": "unclear",
        "training_label": "",
        "review_hint": "Use only for intentionally ambiguous recordings that should not train the model directly.",
    },
}


def normalize_recording_mode(value: str | None) -> str:
    """Normalize and validate an optional guided recording mode id."""
    if value is None:
        return ""
    cleaned = re.sub(r"\s+", "_", str(value).strip().lower())
    if not cleaned:
        return ""
    if cleaned not in GUIDED_RECORDING_MODES:
        raise ValueError(f"Unsupported recording mode: {value!r}")
    return cleaned


def recording_mode_record(value: str | None) -> dict[str, str] | None:
    """Return the persisted metadata record for a guided recording mode."""
    mode = normalize_recording_mode(value)
    if not mode:
        return None
    return dict(GUIDED_RECORDING_MODES[mode])


def guided_training_label(mode: str | Mapping[str, object] | None) -> str:
    """Return the training label implied by a guided mode, or an empty string."""
    if isinstance(mode, Mapping):
        raw_mode = str(mode.get("id", "") or "")
    else:
        raw_mode = mode
    try:
        record = recording_mode_record(raw_mode)
    except ValueError:
        return ""
    return str(record.get("training_label", "") if record else "")
