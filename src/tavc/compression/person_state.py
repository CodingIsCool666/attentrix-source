"""Stable SignalRoom trace schema for semantic feedback compression.

SignalRoom intentionally keeps a rich, evolving person dictionary in
``samples.jsonl``. Compression experiments should not depend directly on that
internal dictionary. This module projects it into versioned sample envelopes
and person states while preserving empty samples, score provenance, location,
freshness, and the final presenter action.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Iterator, Mapping, Sequence


PERSON_STATE_SCHEMA_VERSION = "person_state_v1"
SAMPLE_ENVELOPE_SCHEMA_VERSION = "person_state_sample_v1"
ENGAGEMENT_SCORE_ORDER = (
    "highly_disengaged",
    "disengaged",
    "engaged",
    "highly_engaged",
)
CALIBRATOR_OUTPUT_ORDER = (
    "low_re_engage",
    "confused",
    "engaged",
    "highly_engaged",
)
ALLOWED_STATES = frozenset(CALIBRATOR_OUTPUT_ORDER)
ALLOWED_ACTIONS = frozenset({"re_engage", "clarify", "continue", "deepen", "observe_more"})
ALLOWED_POLICIES = frozenset({"show_feedback", "observe_more", "no_strong_signal"})
ALLOWED_TRACKING_STATUSES = frozenset({"tracked", "current_face_recent_state", "recent_cue"})


@dataclass(frozen=True)
class BBox01:
    """Normalized left/top/right/bottom bounding box."""

    left: float
    top: float
    right: float
    bottom: float

    def __post_init__(self) -> None:
        values = (self.left, self.top, self.right, self.bottom)
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
            raise ValueError("bbox coordinates must be finite values in [0, 1]")
        if self.right < self.left or self.bottom < self.top:
            raise ValueError("bbox right/bottom must not precede left/top")

    @property
    def location_cxcywh(self) -> tuple[float, float, float, float]:
        """Return normalized center-x, center-y, width, and height."""

        return (
            round((self.left + self.right) / 2.0, 6),
            round((self.top + self.bottom) / 2.0, 6),
            round(self.right - self.left, 6),
            round(self.bottom - self.top, 6),
        )

    def as_list(self) -> list[float]:
        return [self.left, self.top, self.right, self.bottom]


@dataclass(frozen=True)
class PersonStateV1:
    """One person's final presenter-feedback state at one sample.

    ``decision_score`` is the product's final policy score. It is deliberately
    not called a probability because guards, temporal rules, and recent-cue
    decay can overwrite it and it is not guaranteed to be calibrated.
    """

    session_id: str
    model_version: str
    sample_index: int
    session_elapsed_s: float
    backend_analysis_ms: float
    page_index: int
    participant_key: str
    track_id: str
    local_track_id: str
    state: str
    action: str
    decision_score: float
    policy_status: str
    visible_now: bool
    tracking_status: str
    cue_age_s: float
    bbox: BBox01 | None
    detector_source: str
    engagement_class_scores: tuple[float, float, float, float] | None
    engagement_score_mode: str | None
    calibrator_output_scores: tuple[float, float, float, float] | None
    signalroom_decision: str | None
    schema_version: str = PERSON_STATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PERSON_STATE_SCHEMA_VERSION:
            raise ValueError(f"unsupported person-state schema: {self.schema_version}")
        if not self.session_id or not self.participant_key or not self.track_id or not self.local_track_id:
            raise ValueError("session and track keys must not be empty")
        if self.sample_index < 1 or self.page_index < 1:
            raise ValueError("sample_index and page_index must be at least 1")
        if not math.isfinite(self.session_elapsed_s) or self.session_elapsed_s < 0.0:
            raise ValueError("session_elapsed_s must be a non-negative finite value")
        if not math.isfinite(self.backend_analysis_ms) or self.backend_analysis_ms < 0.0:
            raise ValueError("backend_analysis_ms must be a non-negative finite value")
        if self.state not in ALLOWED_STATES:
            raise ValueError(f"unsupported final state: {self.state!r}")
        if self.action not in ALLOWED_ACTIONS:
            raise ValueError(f"unsupported final action: {self.action!r}")
        if not 0.0 <= self.decision_score <= 1.0:
            raise ValueError("decision_score must be in [0, 1]")
        if self.policy_status not in ALLOWED_POLICIES:
            raise ValueError(f"unsupported policy status: {self.policy_status!r}")
        if self.tracking_status not in ALLOWED_TRACKING_STATUSES:
            raise ValueError(f"unsupported tracking status: {self.tracking_status!r}")
        if not math.isfinite(self.cue_age_s) or self.cue_age_s < 0.0:
            raise ValueError("cue_age_s must be a non-negative finite value")
        if not self.detector_source:
            raise ValueError("detector_source must not be empty")
        _validate_score_vector(self.engagement_class_scores, "engagement class")
        _validate_score_vector(self.calibrator_output_scores, "calibrator output")

    @property
    def location_cxcywh(self) -> tuple[float, float, float, float] | None:
        return None if self.bbox is None else self.bbox.location_cxcywh

    @property
    def location_is_stale(self) -> bool:
        """Whether the bbox is last-seen rather than a current detection."""

        return not self.visible_now or self.tracking_status == "recent_cue"

    @property
    def decision_score_kind(self) -> str:
        if self.tracking_status == "recent_cue":
            return "decayed_cached_policy_score"
        if self.tracking_status == "current_face_recent_state":
            return "cached_policy_score"
        return "policy_score"

    @property
    def score_context(self) -> str:
        """Describe the age/relationship of model scores to the final action."""

        if self.tracking_status == "recent_cue":
            return "cached_model_output"
        if self.tracking_status == "current_face_recent_state":
            return "current_inconclusive_model_output_with_cached_decision"
        return "current_model_output_before_product_policy"

    @property
    def score_age_s(self) -> float:
        return self.cue_age_s if self.tracking_status == "recent_cue" else 0.0

    def to_wire_dict(self) -> dict[str, object]:
        """Return person-only fields for a sample envelope's wire payload."""

        return {
            "participant_key": self.participant_key,
            "track_id": self.track_id,
            "local_track_id": self.local_track_id,
            "state": self.state,
            "action": self.action,
            "decision_score": self.decision_score,
            "decision_score_kind": self.decision_score_kind,
            "policy_status": self.policy_status,
            "visible_now": self.visible_now,
            "tracking_status": self.tracking_status,
            "cue_age_s": self.cue_age_s,
            "bbox_xyxy": None if self.bbox is None else self.bbox.as_list(),
            "detector_source": self.detector_source,
            "engagement_class_scores": (
                None if self.engagement_class_scores is None else list(self.engagement_class_scores)
            ),
            "engagement_score_mode": self.engagement_score_mode,
            "calibrator_output_scores": (
                None if self.calibrator_output_scores is None else list(self.calibrator_output_scores)
            ),
            "score_context": self.score_context,
            "score_age_s": self.score_age_s,
            "signalroom_decision": self.signalroom_decision,
        }

    def to_dict(self) -> dict[str, object]:
        """Return a flat analysis representation, including derived location."""

        return {
            "schema_version": self.schema_version,
            "session_id": self.session_id,
            "model_version": self.model_version,
            "sample_index": self.sample_index,
            "session_elapsed_s": self.session_elapsed_s,
            "backend_analysis_ms": self.backend_analysis_ms,
            "page_index": self.page_index,
            **self.to_wire_dict(),
            "location_cxcywh": None if self.location_cxcywh is None else list(self.location_cxcywh),
            "location_is_stale": self.location_is_stale,
        }


@dataclass(frozen=True)
class SignalRoomSampleV1:
    """One analyzed frame, including an explicit empty people list."""

    session_id: str
    model_version: str
    sample_index: int
    session_elapsed_s: float
    backend_analysis_ms: float
    page_index: int
    people: tuple[PersonStateV1, ...]
    schema_version: str = SAMPLE_ENVELOPE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SAMPLE_ENVELOPE_SCHEMA_VERSION:
            raise ValueError(f"unsupported sample schema: {self.schema_version}")
        if not self.session_id:
            raise ValueError("session_id must not be empty")
        if self.sample_index < 1 or self.page_index < 1:
            raise ValueError("sample_index and page_index must be at least 1")
        if not math.isfinite(self.session_elapsed_s) or self.session_elapsed_s < 0.0:
            raise ValueError("session_elapsed_s must be a non-negative finite value")
        if not math.isfinite(self.backend_analysis_ms) or self.backend_analysis_ms < 0.0:
            raise ValueError("backend_analysis_ms must be a non-negative finite value")
        participant_keys = [person.participant_key for person in self.people]
        if len(participant_keys) != len(set(participant_keys)):
            raise ValueError("participant_key values must be unique within a sample")
        for person in self.people:
            context = (
                person.session_id,
                person.model_version,
                person.sample_index,
                person.session_elapsed_s,
                person.backend_analysis_ms,
                person.page_index,
            )
            expected = (
                self.session_id,
                self.model_version,
                self.sample_index,
                self.session_elapsed_s,
                self.backend_analysis_ms,
                self.page_index,
            )
            if context != expected:
                raise ValueError("person state context does not match its sample envelope")

    def to_wire_dict(self) -> dict[str, object]:
        return {
            "record_type": "sample",
            "schema_version": self.schema_version,
            "sample_index": self.sample_index,
            "session_elapsed_s": self.session_elapsed_s,
            "backend_analysis_ms": self.backend_analysis_ms,
            "page_index": self.page_index,
            "people": [person.to_wire_dict() for person in self.people],
        }


@dataclass(frozen=True)
class SignalRoomTraceV1:
    """One session's common source timeline for every candidate channel."""

    session_id: str
    model_version: str
    expected_participants: int | None
    nominal_sample_interval_s: float
    samples: tuple[SignalRoomSampleV1, ...]

    def __post_init__(self) -> None:
        if not self.session_id or not self.model_version:
            raise ValueError("trace session_id and model_version must not be empty")
        if self.expected_participants is not None and self.expected_participants < 1:
            raise ValueError("expected_participants must be positive when present")
        if not math.isfinite(self.nominal_sample_interval_s) or self.nominal_sample_interval_s <= 0.0:
            raise ValueError("nominal_sample_interval_s must be positive and finite")
        prior_time = -1.0
        for expected_index, sample in enumerate(self.samples, start=1):
            if sample.session_id != self.session_id or sample.model_version != self.model_version:
                raise ValueError("sample context does not match its trace")
            if sample.sample_index != expected_index:
                raise ValueError("sample indices must be contiguous and start at 1")
            if sample.session_elapsed_s < prior_time:
                raise ValueError("sample times must be non-decreasing")
            prior_time = sample.session_elapsed_s

    @property
    def person_states(self) -> tuple[PersonStateV1, ...]:
        return tuple(person for sample in self.samples for person in sample.people)

    @property
    def rate_duration_s(self) -> float | None:
        """Common rate denominator for all channels derived from this trace.

        SignalRoom timestamps are elapsed from session start. The last sample
        therefore supplies the observed session horizon. A one-interval floor
        makes a single immediate sample measurable; every channel must reuse
        this exact denominator.
        """

        if not self.samples:
            return None
        return max(self.samples[-1].session_elapsed_s, self.nominal_sample_interval_s)


def signalroom_sample_from_mapping(
    sample: Mapping[str, object],
    *,
    model_version: str = "unknown",
) -> SignalRoomSampleV1:
    """Project one current SignalRoom sample into the stable envelope."""

    session_id = _required_string(sample, "session_id")
    sample_index = _required_int(sample, "sample_index")
    session_elapsed_s = _required_nonnegative_float(sample, "captured_at")
    page_index = _required_int(sample, "page_index")
    diagnostics = _required_mapping(sample, "diagnostics")
    backend_analysis_ms = _required_nonnegative_float(diagnostics, "analysis_ms")
    people_value = _required_value(sample, "people")
    if not isinstance(people_value, Sequence) or isinstance(people_value, (str, bytes, bytearray)):
        raise ValueError("people must be a list")

    people: list[PersonStateV1] = []
    for person in people_value:
        if not isinstance(person, Mapping):
            raise ValueError("every people entry must be an object")
        people.append(
            _person_state_from_mapping(
                person,
                session_id=session_id,
                model_version=str(model_version or "unknown"),
                sample_index=sample_index,
                session_elapsed_s=session_elapsed_s,
                backend_analysis_ms=backend_analysis_ms,
                page_index=page_index,
            )
        )
    return SignalRoomSampleV1(
        session_id=session_id,
        model_version=str(model_version or "unknown"),
        sample_index=sample_index,
        session_elapsed_s=session_elapsed_s,
        backend_analysis_ms=backend_analysis_ms,
        page_index=page_index,
        people=tuple(people),
    )


def person_states_from_sample(
    sample: Mapping[str, object],
    *,
    model_version: str = "unknown",
) -> list[PersonStateV1]:
    """Flatten one SignalRoom sample while using strict v1 validation."""

    return list(signalroom_sample_from_mapping(sample, model_version=model_version).people)


def iter_signalroom_samples(
    samples_jsonl: str | Path,
    *,
    model_version: str = "unknown",
) -> Iterator[SignalRoomSampleV1]:
    """Yield sample envelopes and report malformed source line numbers."""

    path = Path(samples_jsonl)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON in {path} at line {line_number}: {exc.msg}") from exc
            if not isinstance(sample, Mapping):
                raise ValueError(f"expected a JSON object in {path} at line {line_number}")
            try:
                yield signalroom_sample_from_mapping(sample, model_version=model_version)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid SignalRoom sample in {path} at line {line_number}: {exc}") from exc


def iter_person_states(
    samples_jsonl: str | Path,
    *,
    model_version: str = "unknown",
) -> Iterator[PersonStateV1]:
    for sample in iter_signalroom_samples(samples_jsonl, model_version=model_version):
        yield from sample.people


def load_signalroom_trace(session_or_samples: str | Path) -> SignalRoomTraceV1:
    """Load one complete session timeline, including zero-person samples."""

    source = Path(session_or_samples)
    samples_path = source / "samples.jsonl" if source.is_dir() else source
    metadata = _read_signalroom_metadata(samples_path)
    model_version = str(metadata.get("model_version", "unknown"))
    samples = tuple(iter_signalroom_samples(samples_path, model_version=model_version))
    session_id = str(metadata.get("session_id", ""))
    if not session_id and samples:
        session_id = samples[0].session_id
    if not session_id:
        session_id = samples_path.parent.name or "unknown_session"
    nominal_interval = _metadata_interval(metadata)
    if nominal_interval is None:
        intervals = [
            later.session_elapsed_s - earlier.session_elapsed_s
            for earlier, later in zip(samples, samples[1:])
            if later.session_elapsed_s > earlier.session_elapsed_s
        ]
        nominal_interval = median(intervals) if intervals else 1.0
    return SignalRoomTraceV1(
        session_id=session_id,
        model_version=model_version,
        expected_participants=_metadata_expected_participants(metadata),
        nominal_sample_interval_s=float(nominal_interval),
        samples=samples,
    )


def load_person_states(session_or_samples: str | Path) -> list[PersonStateV1]:
    """Convenience flat view; rate calculations must use the full trace."""

    return list(load_signalroom_trace(session_or_samples).person_states)


def read_signalroom_model_version(session_or_samples: str | Path) -> str:
    source = Path(session_or_samples)
    samples_path = source / "samples.jsonl" if source.is_dir() else source
    return str(_read_signalroom_metadata(samples_path).get("model_version", "unknown"))


def _person_state_from_mapping(
    person: Mapping[str, object],
    *,
    session_id: str,
    model_version: str,
    sample_index: int,
    session_elapsed_s: float,
    backend_analysis_ms: float,
    page_index: int,
) -> PersonStateV1:
    tracking_status = _required_string(person, "tracking_status")
    if tracking_status == "tracked":
        cue_age_s = _optional_nonnegative_float(person, "cue_age_seconds", default=0.0)
    else:
        cue_age_s = _required_nonnegative_float(person, "cue_age_seconds")
    return PersonStateV1(
        session_id=session_id,
        model_version=model_version,
        sample_index=sample_index,
        session_elapsed_s=session_elapsed_s,
        backend_analysis_ms=backend_analysis_ms,
        page_index=page_index,
        participant_key=_required_string(person, "participant_key"),
        track_id=_required_string(person, "audience_member_id"),
        local_track_id=_required_string(person, "local_track_id"),
        state=_required_string(person, "feedback_3class"),
        action=_required_string(person, "feedback_action"),
        decision_score=_required_unit_float(person, "confidence"),
        policy_status=_required_string(person, "policy_status"),
        visible_now=_required_bool(person, "visible_now"),
        tracking_status=tracking_status,
        cue_age_s=cue_age_s,
        bbox=_optional_bbox(person),
        detector_source=_required_string(person, "detector_source"),
        engagement_class_scores=_optional_score_vector(
            person,
            tuple(f"prob_{index}" for index in range(4)),
            "engagement class",
        ),
        engagement_score_mode=_optional_string(person, "scoring_mode"),
        calibrator_output_scores=_optional_score_vector(
            person,
            tuple(f"calibrator_prob_{label}" for label in CALIBRATOR_OUTPUT_ORDER),
            "calibrator output",
        ),
        signalroom_decision=_optional_string(person, "signalroom_decision"),
    )


def _read_signalroom_metadata(samples_path: Path) -> dict[str, object]:
    state_path = samples_path.parent / "signalroom.json"
    if not state_path.exists():
        return {}
    value = json.loads(state_path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"expected an object in {state_path}")
    return dict(value)


def _metadata_interval(metadata: Mapping[str, object]) -> float | None:
    settings = metadata.get("settings")
    if not isinstance(settings, Mapping) or "capture_interval_seconds" not in settings:
        return None
    interval = _required_nonnegative_float(settings, "capture_interval_seconds")
    return interval if interval > 0.0 else None


def _metadata_expected_participants(metadata: Mapping[str, object]) -> int | None:
    settings = metadata.get("settings")
    if not isinstance(settings, Mapping) or "expected_participants" not in settings:
        return None
    expected = _required_int(settings, "expected_participants")
    if expected < 1:
        raise ValueError("expected_participants must be positive")
    return expected


def _optional_bbox(person: Mapping[str, object]) -> BBox01 | None:
    keys = ("bbox_left", "bbox_top", "bbox_right", "bbox_bottom")
    values = _optional_complete_values(person, keys, "bbox")
    if values is None:
        return None
    return BBox01(*(_unit_float(value) for value in values))


def _optional_score_vector(
    row: Mapping[str, object],
    keys: tuple[str, str, str, str],
    label: str,
) -> tuple[float, float, float, float] | None:
    values = _optional_complete_values(row, keys, f"{label} score vector")
    if values is None:
        return None
    vector = tuple(_unit_float(value) for value in values)
    return vector  # type: ignore[return-value]


def _optional_complete_values(
    row: Mapping[str, object],
    keys: Sequence[str],
    label: str,
) -> tuple[object, ...] | None:
    present = [key in row and row.get(key) is not None and row.get(key) != "" for key in keys]
    if not any(present):
        return None
    if not all(present):
        missing = [key for key, is_present in zip(keys, present) if not is_present]
        raise ValueError(f"partial {label}; missing {', '.join(missing)}")
    return tuple(row[key] for key in keys)


def _validate_score_vector(values: tuple[float, float, float, float] | None, label: str) -> None:
    if values is None:
        return
    if len(values) != 4 or not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"{label} scores must contain four finite values in [0, 1]")
    if not math.isclose(sum(values), 1.0, abs_tol=0.02):
        raise ValueError(f"{label} scores must sum to approximately 1")


def _required_value(row: Mapping[str, object], key: str) -> object:
    if key not in row:
        raise ValueError(f"missing required field {key}")
    return row[key]


def _required_mapping(row: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = _required_value(row, key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be an object")
    return value


def _required_string(row: Mapping[str, object], key: str) -> str:
    value = _required_value(row, key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _optional_string(row: Mapping[str, object], key: str) -> str | None:
    if key not in row or row.get(key) is None or row.get(key) == "":
        return None
    value = row[key]
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string when present")
    return value


def _required_bool(row: Mapping[str, object], key: str) -> bool:
    value = _required_value(row, key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _required_int(row: Mapping[str, object], key: str) -> int:
    value = _required_value(row, key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer")
    return value


def _required_nonnegative_float(row: Mapping[str, object], key: str) -> float:
    value = _required_value(row, key)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be numeric") from exc
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{key} must be non-negative and finite")
    return number


def _optional_nonnegative_float(row: Mapping[str, object], key: str, *, default: float) -> float:
    if key not in row or row.get(key) is None or row.get(key) == "":
        return float(default)
    return _required_nonnegative_float(row, key)


def _required_unit_float(row: Mapping[str, object], key: str) -> float:
    return _unit_float(_required_value(row, key))


def _unit_float(value: object) -> float:
    if isinstance(value, bool):
        raise ValueError(f"expected a finite value in [0, 1], got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"expected a finite value in [0, 1], got {value!r}") from exc
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"expected a finite value in [0, 1], got {value!r}")
    return number
