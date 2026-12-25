"""Common-clock replay and Full-relative semantic fidelity metrics.

Candidate decoders must reconstruct a complete snapshot at every Full source
tick.  This evaluator deliberately does not hold the last value: heartbeat,
TTL, and explicit-clear semantics belong in each candidate decoder and remain
observable here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from tavc.compression.baselines import decode_full_channel
from tavc.compression.person_state import (
    ALLOWED_ACTIONS,
    ALLOWED_POLICIES,
    ALLOWED_STATES,
    ALLOWED_TRACKING_STATUSES,
    BBox01,
    SAMPLE_ENVELOPE_SCHEMA_VERSION,
)


COMMON_CLOCK_TIME_TOLERANCE_S = 1e-6


@dataclass(frozen=True)
class ReplayTick:
    """One query time on the source Full timeline."""

    sample_index: int
    elapsed_s: float

    def __post_init__(self) -> None:
        if self.sample_index < 1:
            raise ValueError("replay sample_index must be at least 1")
        if not math.isfinite(self.elapsed_s) or self.elapsed_s < 0.0:
            raise ValueError("replay elapsed_s must be non-negative and finite")


@dataclass(frozen=True)
class DisplayCue:
    """One person-level cue that the candidate says should be shown now."""

    participant_key: str
    state: str
    action: str
    policy_status: str
    page_index: int
    location_cxcywh: tuple[float, float, float, float] | None
    visible_now: bool = True
    tracking_status: str = "tracked"
    cue_age_s: float = 0.0
    confidence_pct: int | None = None

    def __post_init__(self) -> None:
        if not self.participant_key:
            raise ValueError("participant_key must not be empty")
        if self.state not in ALLOWED_STATES:
            raise ValueError(f"unsupported replay state: {self.state!r}")
        if self.action not in ALLOWED_ACTIONS:
            raise ValueError(f"unsupported replay action: {self.action!r}")
        if self.policy_status not in ALLOWED_POLICIES:
            raise ValueError(f"unsupported replay policy status: {self.policy_status!r}")
        if self.page_index < 1:
            raise ValueError("cue page_index must be at least 1")
        if not isinstance(self.visible_now, bool):
            raise ValueError("visible_now must be a boolean")
        if self.tracking_status not in ALLOWED_TRACKING_STATUSES:
            raise ValueError(f"unsupported replay tracking status: {self.tracking_status!r}")
        if not math.isfinite(self.cue_age_s) or self.cue_age_s < 0.0:
            raise ValueError("cue_age_s must be non-negative and finite")
        if self.confidence_pct is not None:
            if (
                isinstance(self.confidence_pct, bool)
                or not isinstance(self.confidence_pct, int)
                or not 0 <= self.confidence_pct <= 100
            ):
                raise ValueError("confidence_pct must be an integer in [0, 100] when present")
        if self.location_cxcywh is not None:
            if len(self.location_cxcywh) != 4:
                raise ValueError("location_cxcywh must contain cx, cy, width, height")
            cx, cy, width, height = self.location_cxcywh
            values = (cx, cy, width, height)
            if not all(
                not isinstance(value, bool)
                and math.isfinite(value)
                and 0.0 <= value <= 1.0
                for value in values
            ):
                raise ValueError("location_cxcywh values must be finite and in [0, 1]")

    @property
    def display_signature(self) -> tuple[str, str, int, bool, int | None]:
        """Presenter-visible content, excluding only continuous bbox jitter."""

        return (
            self.state,
            self.action,
            self.page_index,
            self.visible_now,
            self.confidence_pct,
        )


@dataclass(frozen=True)
class ReplayFrame:
    """Complete set of shown cues at one common-clock tick."""

    tick: ReplayTick
    shown_cues: tuple[DisplayCue, ...]

    def __post_init__(self) -> None:
        keys = [cue.participant_key for cue in self.shown_cues]
        if len(keys) != len(set(keys)):
            raise ValueError("participant_key values must be unique within a replay frame")

    @property
    def by_key(self) -> dict[str, DisplayCue]:
        return {cue.participant_key: cue for cue in self.shown_cues}


@dataclass(frozen=True)
class ReplayTimeline:
    """A decoded channel sampled on the Full query clock."""

    name: str
    session_id: str
    nominal_sample_interval_s: float
    frames: tuple[ReplayFrame, ...]

    def __post_init__(self) -> None:
        if not self.name or not self.session_id:
            raise ValueError("timeline name and session_id must not be empty")
        if (
            not math.isfinite(self.nominal_sample_interval_s)
            or self.nominal_sample_interval_s <= 0.0
        ):
            raise ValueError("nominal_sample_interval_s must be positive and finite")
        prior_time = -1.0
        for expected_index, frame in enumerate(self.frames, start=1):
            if frame.tick.sample_index != expected_index:
                raise ValueError("replay sample indices must be contiguous and start at 1")
            if frame.tick.elapsed_s < prior_time:
                raise ValueError("replay timestamps must be non-decreasing")
            prior_time = frame.tick.elapsed_s

    @property
    def participant_keys(self) -> frozenset[str]:
        return frozenset(cue.participant_key for frame in self.frames for cue in frame.shown_cues)

    @property
    def rate_duration_s(self) -> float | None:
        if not self.frames:
            return None
        return max(self.frames[-1].tick.elapsed_s, self.nominal_sample_interval_s)


@dataclass(frozen=True)
class EvaluationConfig:
    """Task-level decisions that must be held fixed across candidates."""

    concern_actions: frozenset[str] = frozenset({"clarify", "re_engage"})
    target_radius: float = 0.05
    pairing_radius: float = 0.20
    reaction_deadlines_s: tuple[float, ...] = (1.0, 5.0)
    event_match_window_s: float | None = None

    def __post_init__(self) -> None:
        if not self.concern_actions or not self.concern_actions <= ALLOWED_ACTIONS:
            raise ValueError("concern_actions must be a non-empty subset of allowed actions")
        if not math.isfinite(self.target_radius) or self.target_radius < 0.0:
            raise ValueError("target_radius must be non-negative and finite")
        if not math.isfinite(self.pairing_radius) or self.pairing_radius < self.target_radius:
            raise ValueError("pairing_radius must be finite and at least target_radius")
        if any(not math.isfinite(value) or value < 0.0 for value in self.reaction_deadlines_s):
            raise ValueError("reaction deadlines must be non-negative and finite")
        if tuple(sorted(set(self.reaction_deadlines_s))) != self.reaction_deadlines_s:
            raise ValueError("reaction deadlines must be unique and increasing")
        if self.event_match_window_s is not None:
            if not math.isfinite(self.event_match_window_s) or self.event_match_window_s < 0.0:
                raise ValueError("event_match_window_s must be non-negative and finite")
            if self.reaction_deadlines_s and self.event_match_window_s < max(
                self.reaction_deadlines_s
            ):
                raise ValueError("event_match_window_s must cover every reaction deadline")

    @property
    def resolved_event_match_window_s(self) -> float:
        if self.event_match_window_s is not None:
            return self.event_match_window_s
        return max(self.reaction_deadlines_s, default=0.0)


@dataclass(frozen=True)
class TransitionCounts:
    """Presenter-facing cue changes on one reconstructed timeline."""

    onsets: int
    clears: int
    content_switches: int
    shown_person_ticks: int
    max_simultaneous_cues: int
    shown_person_seconds: float
    any_cue_visible_seconds: float

    @property
    def total_updates(self) -> int:
        return self.onsets + self.clears + self.content_switches

    def to_dict(self, duration_s: float | None) -> dict[str, object]:
        return {
            "onsets": self.onsets,
            "clears": self.clears,
            "content_switches": self.content_switches,
            "total_updates": self.total_updates,
            "shown_person_ticks": self.shown_person_ticks,
            "max_simultaneous_cues": self.max_simultaneous_cues,
            "shown_person_seconds": round(self.shown_person_seconds, 6),
            "any_cue_visible_seconds": round(self.any_cue_visible_seconds, 6),
            "average_simultaneous_cues": _round_optional(
                _ratio(self.shown_person_seconds, duration_s or 0.0)
            ),
            "any_cue_visible_fraction": _round_optional(
                _ratio(self.any_cue_visible_seconds, duration_s or 0.0)
            ),
            "onsets_per_minute": _round_optional(_per_minute(self.onsets, duration_s)),
            "clears_per_minute": _round_optional(_per_minute(self.clears, duration_s)),
            "content_switches_per_minute": _round_optional(
                _per_minute(self.content_switches, duration_s)
            ),
            "total_updates_per_minute": _round_optional(
                _per_minute(self.total_updates, duration_s)
            ),
        }


def full_reference_timeline(
    manifest: Mapping[str, object],
    decoded_samples: Sequence[Mapping[str, object]],
) -> ReplayTimeline:
    """Convert a validated Full wire stream into shown-cue snapshots.

    SignalRoom currently draws every entry in the per-person list, including a
    recent cue with ``visible_now=False``.  Therefore every Full person record
    is a shown cue here; an empty people list is an explicit all-clear frame.
    """

    session_id = _required_string(manifest, "session_id")
    nominal_interval = _required_positive_float(manifest, "nominal_sample_interval_s")
    frames: list[ReplayFrame] = []
    for row in decoded_samples:
        if row.get("schema_version") != SAMPLE_ENVELOPE_SCHEMA_VERSION:
            raise ValueError("unsupported replay sample schema")
        sample_index = _required_int(row, "sample_index")
        elapsed_s = _required_nonnegative_float(row, "session_elapsed_s")
        page_index = _required_int(row, "page_index")
        if page_index < 1:
            raise ValueError("sample page_index must be at least 1")
        people = row.get("people")
        if not isinstance(people, Sequence) or isinstance(people, (str, bytes, bytearray)):
            raise ValueError("Full replay people must be a list")
        cues: list[DisplayCue] = []
        for person in people:
            if not isinstance(person, Mapping):
                raise ValueError("every Full replay person must be an object")
            cues.append(
                DisplayCue(
                    participant_key=_required_string(person, "participant_key"),
                    state=_required_string(person, "state"),
                    action=_required_string(person, "action"),
                    policy_status=_required_string(person, "policy_status"),
                    page_index=page_index,
                    location_cxcywh=_location_from_wire_person(person),
                    visible_now=_required_bool(person, "visible_now"),
                    tracking_status=_required_string(person, "tracking_status"),
                    cue_age_s=_required_nonnegative_float(person, "cue_age_s"),
                    confidence_pct=_display_confidence_percent(person),
                )
            )
        frames.append(
            ReplayFrame(
                tick=ReplayTick(sample_index=sample_index, elapsed_s=elapsed_s),
                shown_cues=tuple(cues),
            )
        )
    return ReplayTimeline(
        name="full",
        session_id=session_id,
        nominal_sample_interval_s=nominal_interval,
        frames=tuple(frames),
    )


def replay_full_channel(payload: bytes) -> ReplayTimeline:
    """Decode Full JSONL directly into the common replay representation."""

    manifest, samples = decode_full_channel(payload)
    return full_reference_timeline(manifest, samples)


def replay_on_full_clock(
    reference: ReplayTimeline,
    candidate_name: str,
    candidate_reconstructor: Callable[[ReplayTick], Sequence[DisplayCue]],
) -> ReplayTimeline:
    """Query a stateful candidate decoder at every Full tick.

    The callback must return the complete current snapshot.  This helper does
    not add hold-last-value or TTL behavior on the candidate's behalf.  A
    candidate with timed messages must apply messages at or before the current
    tick before returning its snapshot, and expire a held cue when age >= TTL.
    """

    frames = tuple(
        ReplayFrame(frame.tick, tuple(candidate_reconstructor(frame.tick)))
        for frame in reference.frames
    )
    return ReplayTimeline(
        name=candidate_name,
        session_id=reference.session_id,
        nominal_sample_interval_s=reference.nominal_sample_interval_s,
        frames=frames,
    )


def validate_common_clock(
    reference: ReplayTimeline,
    candidate: ReplayTimeline,
    *,
    tolerance_s: float = COMMON_CLOCK_TIME_TOLERANCE_S,
) -> None:
    """Reject candidates that are not reconstructed on every source tick."""

    if reference.session_id != candidate.session_id:
        raise ValueError("reference and candidate session_id values differ")
    if len(reference.frames) != len(candidate.frames):
        raise ValueError("reference and candidate must contain the same number of replay ticks")
    for reference_frame, candidate_frame in zip(reference.frames, candidate.frames):
        if reference_frame.tick.sample_index != candidate_frame.tick.sample_index:
            raise ValueError("reference and candidate sample indices differ")
        if not math.isclose(
            reference_frame.tick.elapsed_s,
            candidate_frame.tick.elapsed_s,
            rel_tol=0.0,
            abs_tol=tolerance_s,
        ):
            raise ValueError("reference and candidate replay timestamps differ")


def _resolved_rate_duration(
    timeline: ReplayTimeline,
    override_s: float | None,
) -> float | None:
    if override_s is None:
        return timeline.rate_duration_s
    if (
        isinstance(override_s, bool)
        or not math.isfinite(override_s)
        or override_s <= 0.0
    ):
        raise ValueError("rate_duration_s must be positive and finite when provided")
    if (
        timeline.frames
        and override_s + COMMON_CLOCK_TIME_TOLERANCE_S
        < timeline.frames[-1].tick.elapsed_s
    ):
        raise ValueError("rate_duration_s cannot end before the final replay tick")
    return float(override_s)


def cue_transition_counts(
    timeline: ReplayTimeline,
    config: EvaluationConfig | None = None,
    *,
    rate_duration_s: float | None = None,
) -> TransitionCounts:
    """Count visible UI changes without relying only on temporary track IDs."""

    settings = config or EvaluationConfig()
    previous: tuple[DisplayCue, ...] = ()
    onsets = 0
    clears = 0
    content_switches = 0
    shown_person_ticks = 0
    max_simultaneous = 0
    shown_person_seconds = 0.0
    any_cue_visible_seconds = 0.0
    duration_s = _resolved_rate_duration(timeline, rate_duration_s)
    for position, frame in enumerate(timeline.frames):
        current = frame.shown_cues
        pairs, unmatched_previous, unmatched_current, _methods = _pair_cues(
            previous,
            current,
            settings,
        )
        onsets += len(unmatched_current)
        clears += len(unmatched_previous)
        content_switches += sum(
            earlier.display_signature != later.display_signature for earlier, later in pairs
        )
        shown_person_ticks += len(frame.shown_cues)
        max_simultaneous = max(max_simultaneous, len(current))
        interval_end = (
            timeline.frames[position + 1].tick.elapsed_s
            if position + 1 < len(timeline.frames)
            else duration_s
        )
        interval_s = (
            max(float(interval_end) - frame.tick.elapsed_s, 0.0)
            if interval_end is not None
            else 0.0
        )
        shown_person_seconds += len(current) * interval_s
        if current:
            any_cue_visible_seconds += interval_s
        previous = current
    return TransitionCounts(
        onsets=onsets,
        clears=clears,
        content_switches=content_switches,
        shown_person_ticks=shown_person_ticks,
        max_simultaneous_cues=max_simultaneous,
        shown_person_seconds=shown_person_seconds,
        any_cue_visible_seconds=any_cue_visible_seconds,
    )


def evaluate_full_relative(
    reference: ReplayTimeline,
    candidate: ReplayTimeline,
    config: EvaluationConfig | None = None,
    *,
    rate_duration_s: float | None = None,
) -> dict[str, object]:
    """Compare candidate snapshots with Full on the common source clock."""

    settings = config or EvaluationConfig()
    validate_common_clock(reference, candidate)
    reference_observations = sum(len(frame.shown_cues) for frame in reference.frames)
    candidate_observations = sum(len(frame.shown_cues) for frame in candidate.frames)
    reference_recent_observations = sum(
        not cue.visible_now for frame in reference.frames for cue in frame.shown_cues
    )
    candidate_recent_observations = sum(
        not cue.visible_now for frame in candidate.frames for cue in frame.shown_cues
    )
    matched_shown = missed = extra = 0
    state_matches = action_matches = policy_matches = exact_semantic_matches = 0
    concern_tp = concern_fp = concern_fn = 0
    page_matches = 0
    reference_locations = 0
    comparable_locations = 0
    target_matches = 0
    action_target_matches = 0
    paired_exact_key_matches = 0
    spatial_pairs = 0
    exact_key_fallback_pairs = 0
    squared_center_errors: list[float] = []
    visible_now_matches = 0
    tracking_status_matches = 0
    exact_freshness_matches = 0
    cue_age_absolute_errors: list[float] = []
    cue_age_squared_errors: list[float] = []
    reference_confidence_values = 0
    comparable_confidence_values = 0
    exact_confidence_matches = 0
    confidence_absolute_errors: list[float] = []

    for reference_frame, candidate_frame in zip(reference.frames, candidate.frames):
        reference_cues = reference_frame.shown_cues
        candidate_cues = candidate_frame.shown_cues
        pairs, unmatched_reference, unmatched_candidate, methods = _pair_cues(
            reference_cues,
            candidate_cues,
            settings,
        )
        matched_shown += len(pairs)
        missed += len(unmatched_reference)
        extra += len(unmatched_candidate)
        spatial_pairs += methods["spatial"]
        exact_key_fallback_pairs += methods["exact_key_fallback"]
        reference_locations += sum(cue.location_cxcywh is not None for cue in reference_cues)

        for reference_cue, candidate_cue in pairs:
            paired_exact_key_matches += (
                reference_cue.participant_key == candidate_cue.participant_key
            )
            same_visibility = reference_cue.visible_now == candidate_cue.visible_now
            same_tracking = reference_cue.tracking_status == candidate_cue.tracking_status
            visible_now_matches += same_visibility
            tracking_status_matches += same_tracking
            exact_freshness_matches += same_visibility and same_tracking
            cue_age_error = candidate_cue.cue_age_s - reference_cue.cue_age_s
            cue_age_absolute_errors.append(abs(cue_age_error))
            cue_age_squared_errors.append(cue_age_error**2)
            same_state = reference_cue.state == candidate_cue.state
            same_action = reference_cue.action == candidate_cue.action
            same_policy = reference_cue.policy_status == candidate_cue.policy_status
            state_matches += same_state
            action_matches += same_action
            policy_matches += same_policy
            exact_semantic_matches += same_state and same_action and same_policy
            if reference_cue.confidence_pct is not None:
                reference_confidence_values += 1
                if candidate_cue.confidence_pct is not None:
                    comparable_confidence_values += 1
                    confidence_error = abs(
                        candidate_cue.confidence_pct - reference_cue.confidence_pct
                    )
                    confidence_absolute_errors.append(float(confidence_error))
                    exact_confidence_matches += confidence_error == 0
            same_page = reference_cue.page_index == candidate_cue.page_index
            page_matches += same_page
            reference_concern = _is_concern(reference_cue, settings)
            candidate_concern = _is_concern(candidate_cue, settings)
            if reference_concern and candidate_concern:
                concern_tp += 1
            elif candidate_concern:
                concern_fp += 1
            elif reference_concern:
                concern_fn += 1

            if reference_cue.location_cxcywh is None:
                continue
            if (
                candidate_cue.location_cxcywh is None
                or not same_page
            ):
                continue
            comparable_locations += 1
            center_error_squared = _center_error_squared(reference_cue, candidate_cue)
            squared_center_errors.append(center_error_squared)
            if math.sqrt(center_error_squared) <= settings.target_radius:
                target_matches += 1
                action_target_matches += same_action

        concern_fn += sum(_is_concern(cue, settings) for cue in unmatched_reference)
        concern_fp += sum(_is_concern(cue, settings) for cue in unmatched_candidate)

    display_metrics = _binary_metrics(matched_shown, extra, missed, 0)
    concern_metrics = _binary_metrics(concern_tp, concern_fp, concern_fn, 0)
    resolved_rate_duration_s = _resolved_rate_duration(reference, rate_duration_s)
    reference_transitions = cue_transition_counts(
        reference,
        settings,
        rate_duration_s=resolved_rate_duration_s,
    )
    candidate_transitions = cue_transition_counts(
        candidate,
        settings,
        rate_duration_s=resolved_rate_duration_s,
    )
    reference_load = reference_transitions.to_dict(resolved_rate_duration_s)
    candidate_load = candidate_transitions.to_dict(resolved_rate_duration_s)
    concern_events = _concern_event_metrics(reference, candidate, settings)
    center_rmse = (
        math.sqrt(sum(squared_center_errors) / len(squared_center_errors))
        if squared_center_errors
        else None
    )

    return {
        "comparison_scope": "full_relative_fidelity",
        "reference_is_ground_truth": False,
        "contract": {
            "clock": "full_sample_index_and_session_elapsed_s",
            "candidate_snapshot_required_every_tick": True,
            "evaluator_applies_implicit_hold": False,
            "same_tick_event_order": "apply_event_then_snapshot",
            "ttl_expiry_boundary": "expire_when_age_gte_ttl",
            "full_person_record_semantics": "shown",
            "concern_actions": sorted(settings.concern_actions),
            "target_radius_normalized": settings.target_radius,
            "pairing_radius_normalized": settings.pairing_radius,
            "cue_pairing": (
                "minimum_total_spatial_distance_then_exact_key_only_if_location_missing"
            ),
            "unobserved_true_negatives_counted": False,
            "reaction_deadlines_s": list(settings.reaction_deadlines_s),
            "event_match_window_s": settings.resolved_event_match_window_s,
            "concern_event_latency_scope": "generic_alert_and_exact_action_reported_separately",
        },
        "clock": {
            "query_ticks": len(reference.frames),
            "reference_temporary_keys": len(reference.participant_keys),
            "candidate_temporary_keys": len(candidate.participant_keys),
            "reference_person_ticks": reference_observations,
            "candidate_person_ticks": candidate_observations,
            "paired_person_ticks": matched_shown,
            "rate_duration_s": resolved_rate_duration_s,
        },
        "display": {
            "matched_shown": matched_shown,
            "missed_reference_shown": missed,
            "extra_candidate_shown": extra,
            "shown_precision_vs_full": display_metrics["precision"],
            "shown_recall_vs_full": display_metrics["recall"],
            "shown_f1_vs_full": display_metrics["f1"],
            "shown_set_jaccard_vs_full": _ratio(
                matched_shown,
                matched_shown + missed + extra,
            ),
            "hidden_agreement": None,
            "hidden_agreement_reason": "no fixed identity roster for unobserved true negatives",
        },
        "temporary_track_keys": {
            "scope": "engineering_diagnostic_not_presenter_identity",
            "paired_exact_key_matches": paired_exact_key_matches,
            "reference_key_observations": reference_observations,
            "candidate_key_observations": candidate_observations,
            "exact_key_recall": _ratio(paired_exact_key_matches, reference_observations),
            "exact_key_precision": _ratio(paired_exact_key_matches, candidate_observations),
            "spatial_pairs": spatial_pairs,
            "exact_key_fallback_pairs": exact_key_fallback_pairs,
        },
        "semantic": {
            "matched_shown_denominator": matched_shown,
            "state_matches": state_matches,
            "state_agreement_when_matched_shown": _ratio(state_matches, matched_shown),
            "action_matches": action_matches,
            "action_agreement_when_matched_shown": _ratio(action_matches, matched_shown),
            "policy_matches": policy_matches,
            "policy_agreement_when_matched_shown": _ratio(policy_matches, matched_shown),
            "exact_semantic_matches": exact_semantic_matches,
            "exact_semantic_agreement_when_matched_shown": _ratio(
                exact_semantic_matches, matched_shown
            ),
        },
        "confidence_display": {
            "unit": "integer_percentage_points_as_rendered",
            "reference_denominator": reference_confidence_values,
            "comparable_count": comparable_confidence_values,
            "coverage": _ratio(comparable_confidence_values, reference_confidence_values),
            "exact_matches": exact_confidence_matches,
            "exact_accuracy_vs_full": _ratio(
                exact_confidence_matches,
                reference_confidence_values,
            ),
            "mae_percentage_points_when_comparable": _mean(confidence_absolute_errors),
            "max_absolute_error_percentage_points_when_comparable": (
                max(confidence_absolute_errors) if confidence_absolute_errors else None
            ),
        },
        "freshness": {
            "matched_shown_denominator": matched_shown,
            "reference_recent_person_ticks": reference_recent_observations,
            "candidate_recent_person_ticks": candidate_recent_observations,
            "visible_now_matches": visible_now_matches,
            "visible_now_agreement": _ratio(visible_now_matches, matched_shown),
            "tracking_status_matches": tracking_status_matches,
            "tracking_status_agreement": _ratio(tracking_status_matches, matched_shown),
            "exact_freshness_matches": exact_freshness_matches,
            "exact_freshness_agreement": _ratio(exact_freshness_matches, matched_shown),
            "cue_age_mae_s": _mean(cue_age_absolute_errors),
            "cue_age_rmse_s": (
                math.sqrt(sum(cue_age_squared_errors) / len(cue_age_squared_errors))
                if cue_age_squared_errors
                else None
            ),
        },
        "concern_person_ticks": {
            "true_positive": concern_tp,
            "false_positive": concern_fp,
            "false_negative": concern_fn,
            "true_negative": None,
            "precision_vs_full": concern_metrics["precision"],
            "recall_vs_full": concern_metrics["recall"],
            "f1_vs_full": concern_metrics["f1"],
        },
        "concern_events": concern_events,
        "location": {
            "page_comparison_denominator": matched_shown,
            "page_matches": page_matches,
            "page_accuracy_when_matched_shown": _ratio(page_matches, matched_shown),
            "reference_location_denominator": reference_locations,
            "location_comparable_count": comparable_locations,
            "location_coverage": _ratio(comparable_locations, reference_locations),
            "center_rmse_normalized": center_rmse,
            "target_matches_at_radius": target_matches,
            "target_accuracy_at_radius": _ratio(target_matches, reference_locations),
            "action_and_target_matches": action_target_matches,
            "action_and_target_accuracy": _ratio(
                action_target_matches,
                reference_locations,
            ),
        },
        "presenter_load": {
            "reference": reference_load,
            "candidate": candidate_load,
            "candidate_minus_reference": {
                field: candidate_load[field] - reference_load[field]
                for field in (
                    "onsets",
                    "clears",
                    "content_switches",
                    "total_updates",
                    "shown_person_ticks",
                    "max_simultaneous_cues",
                    "shown_person_seconds",
                    "any_cue_visible_seconds",
                )
            },
        },
    }


def _pair_cues(
    reference_cues: Sequence[DisplayCue],
    candidate_cues: Sequence[DisplayCue],
    config: EvaluationConfig,
) -> tuple[
    list[tuple[DisplayCue, DisplayCue]],
    list[DisplayCue],
    list[DisplayCue],
    dict[str, int],
]:
    """Pair visible cues by page/location before consulting temporary IDs."""

    reference_values = tuple(reference_cues)
    candidate_values = tuple(candidate_cues)
    matched_reference: set[int] = set()
    matched_candidate: set[int] = set()
    indexed_pairs: list[tuple[int, int]] = []
    methods = {"spatial": 0, "exact_key_fallback": 0}

    spatial_reference = [
        index for index, cue in enumerate(reference_values) if cue.location_cxcywh is not None
    ]
    spatial_candidate = [
        index for index, cue in enumerate(candidate_values) if cue.location_cxcywh is not None
    ]
    if spatial_reference and spatial_candidate:
        invalid_cost = (min(len(spatial_reference), len(spatial_candidate)) + 1) * (
            max(config.pairing_radius, math.sqrt(2.0)) + 1.0
        )
        costs: list[list[float]] = []
        for reference_index in spatial_reference:
            row: list[float] = []
            reference_cue = reference_values[reference_index]
            for candidate_index in spatial_candidate:
                candidate_cue = candidate_values[candidate_index]
                distance = math.sqrt(_center_error_squared(reference_cue, candidate_cue))
                if (
                    reference_cue.page_index == candidate_cue.page_index
                    and distance <= config.pairing_radius
                ):
                    row.append(distance)
                else:
                    row.append(invalid_cost)
            costs.append(row)
        for spatial_reference_index, spatial_candidate_index in _minimum_cost_assignment(costs):
            if costs[spatial_reference_index][spatial_candidate_index] > config.pairing_radius:
                continue
            reference_index = spatial_reference[spatial_reference_index]
            candidate_index = spatial_candidate[spatial_candidate_index]
            matched_reference.add(reference_index)
            matched_candidate.add(candidate_index)
            indexed_pairs.append((reference_index, candidate_index))
            methods["spatial"] += 1

    remaining_candidate_by_key = {
        cue.participant_key: index
        for index, cue in enumerate(candidate_values)
        if index not in matched_candidate
    }
    for reference_index, reference_cue in enumerate(reference_values):
        if reference_index in matched_reference:
            continue
        candidate_index = remaining_candidate_by_key.get(reference_cue.participant_key)
        if candidate_index is None or candidate_index in matched_candidate:
            continue
        candidate_cue = candidate_values[candidate_index]
        if (
            reference_cue.location_cxcywh is not None
            and candidate_cue.location_cxcywh is not None
        ):
            continue
        matched_reference.add(reference_index)
        matched_candidate.add(candidate_index)
        indexed_pairs.append((reference_index, candidate_index))
        methods["exact_key_fallback"] += 1

    indexed_pairs.sort()
    pairs = [
        (reference_values[reference_index], candidate_values[candidate_index])
        for reference_index, candidate_index in indexed_pairs
    ]
    unmatched_reference = [
        cue for index, cue in enumerate(reference_values) if index not in matched_reference
    ]
    unmatched_candidate = [
        cue for index, cue in enumerate(candidate_values) if index not in matched_candidate
    ]
    return pairs, unmatched_reference, unmatched_candidate, methods


def _minimum_cost_assignment(costs: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Return a deterministic rectangular Hungarian assignment."""

    if not costs or not costs[0]:
        return []
    row_count = len(costs)
    column_count = len(costs[0])
    if any(len(row) != column_count for row in costs):
        raise ValueError("assignment cost rows must have equal length")
    if row_count <= column_count:
        return _hungarian_rows_to_columns(costs)
    transposed = [
        [float(costs[row][column]) for row in range(row_count)]
        for column in range(column_count)
    ]
    return [
        (column, row)
        for row, column in _hungarian_rows_to_columns(transposed)
    ]


def _hungarian_rows_to_columns(costs: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Hungarian algorithm for a matrix with no more rows than columns."""

    row_count = len(costs)
    column_count = len(costs[0])
    potentials_rows = [0.0] * (row_count + 1)
    potentials_columns = [0.0] * (column_count + 1)
    column_match = [0] * (column_count + 1)
    predecessor = [0] * (column_count + 1)
    for row in range(1, row_count + 1):
        column_match[0] = row
        current_column = 0
        minimum = [math.inf] * (column_count + 1)
        used = [False] * (column_count + 1)
        while True:
            used[current_column] = True
            current_row = column_match[current_column]
            delta = math.inf
            next_column = 0
            for column in range(1, column_count + 1):
                if used[column]:
                    continue
                reduced_cost = (
                    float(costs[current_row - 1][column - 1])
                    - potentials_rows[current_row]
                    - potentials_columns[column]
                )
                if reduced_cost < minimum[column]:
                    minimum[column] = reduced_cost
                    predecessor[column] = current_column
                if minimum[column] < delta:
                    delta = minimum[column]
                    next_column = column
            for column in range(column_count + 1):
                if used[column]:
                    potentials_rows[column_match[column]] += delta
                    potentials_columns[column] -= delta
                else:
                    minimum[column] -= delta
            current_column = next_column
            if column_match[current_column] == 0:
                break
        while True:
            previous_column = predecessor[current_column]
            column_match[current_column] = column_match[previous_column]
            current_column = previous_column
            if current_column == 0:
                break
    return [
        (column_match[column] - 1, column - 1)
        for column in range(1, column_count + 1)
        if column_match[column] != 0
    ]


@dataclass(frozen=True)
class _ConcernEpisode:
    participant_key: str
    start_position: int
    end_position: int
    start_time_s: float
    action: str
    page_index: int
    location_cxcywh: tuple[float, float, float, float] | None


@dataclass
class _OpenConcernEpisode:
    start_cue: DisplayCue
    last_cue: DisplayCue
    start_position: int
    end_position: int
    start_time_s: float


def _concern_episodes(
    timeline: ReplayTimeline,
    config: EvaluationConfig,
) -> list[_ConcernEpisode]:
    episodes: list[_ConcernEpisode] = []
    active: list[_OpenConcernEpisode] = []
    for position, frame in enumerate(timeline.frames):
        current = tuple(cue for cue in frame.shown_cues if _is_concern(cue, config))
        previous = tuple(episode.last_cue for episode in active)
        pairs, unmatched_previous, unmatched_current, _methods = _pair_cues(
            previous,
            current,
            config,
        )
        active_by_last_cue = {id(episode.last_cue): episode for episode in active}
        next_active: list[_OpenConcernEpisode] = []
        for previous_cue, current_cue in pairs:
            episode = active_by_last_cue[id(previous_cue)]
            episode.last_cue = current_cue
            episode.end_position = position
            next_active.append(episode)
        for previous_cue in unmatched_previous:
            episodes.append(_closed_episode(active_by_last_cue[id(previous_cue)]))
        for current_cue in unmatched_current:
            next_active.append(
                _OpenConcernEpisode(
                    start_cue=current_cue,
                    last_cue=current_cue,
                    start_position=position,
                    end_position=position,
                    start_time_s=frame.tick.elapsed_s,
                )
            )
        active = next_active
    episodes.extend(_closed_episode(episode) for episode in active)
    return sorted(episodes, key=lambda event: (event.start_time_s, event.participant_key))


def _closed_episode(episode: _OpenConcernEpisode) -> _ConcernEpisode:
    return _ConcernEpisode(
        participant_key=episode.start_cue.participant_key,
        start_position=episode.start_position,
        end_position=episode.end_position,
        start_time_s=episode.start_time_s,
        action=episode.start_cue.action,
        page_index=episode.start_cue.page_index,
        location_cxcywh=episode.start_cue.location_cxcywh,
    )


def _concern_event_metrics(
    reference: ReplayTimeline,
    candidate: ReplayTimeline,
    config: EvaluationConfig,
) -> dict[str, object]:
    reference_events = _concern_episodes(reference, config)
    candidate_events = _concern_episodes(candidate, config)
    pre_existing_candidate_events: set[int] = set()
    for reference_event in reference_events:
        for index, candidate_event in enumerate(candidate_events):
            if (
                _same_event_target(reference_event, candidate_event, config)
                and candidate_event.start_time_s < reference_event.start_time_s
                and candidate_event.end_position >= reference_event.start_position
            ):
                pre_existing_candidate_events.add(index)

    matched_event_pairs: list[tuple[int, int]] = []
    if reference_events and candidate_events:
        window = config.resolved_event_match_window_s
        invalid_cost = (min(len(reference_events), len(candidate_events)) + 1) * (
            max(window, 1.0) + 1.0
        )
        event_costs: list[list[float]] = []
        for reference_event in reference_events:
            row: list[float] = []
            for candidate_event in candidate_events:
                signed_lag = candidate_event.start_time_s - reference_event.start_time_s
                if (
                    _same_event_target(reference_event, candidate_event, config)
                    and 0.0 <= signed_lag <= window
                ):
                    row.append(signed_lag)
                else:
                    row.append(invalid_cost)
            event_costs.append(row)
        for reference_index, candidate_index in _minimum_cost_assignment(event_costs):
            if event_costs[reference_index][candidate_index] <= window:
                matched_event_pairs.append((reference_index, candidate_index))

    signed_onset_lags = [
        candidate_events[candidate_index].start_time_s
        - reference_events[reference_index].start_time_s
        for reference_index, candidate_index in matched_event_pairs
    ]
    action_correct_lags = [
        candidate_events[candidate_index].start_time_s
        - reference_events[reference_index].start_time_s
        for reference_index, candidate_index in matched_event_pairs
        if candidate_events[candidate_index].action == reference_events[reference_index].action
    ]
    matched = len(matched_event_pairs)
    action_correct_matched = len(action_correct_lags)
    false_negative = len(reference_events) - matched
    false_positive = len(candidate_events) - matched
    metrics = _binary_metrics(matched, false_positive, false_negative, 0)
    action_correct_metrics = _binary_metrics(
        action_correct_matched,
        len(candidate_events) - action_correct_matched,
        len(reference_events) - action_correct_matched,
        0,
    )
    return {
        "reference_events": len(reference_events),
        "candidate_events": len(candidate_events),
        "matched_events": matched,
        "matched_action_correct_events": action_correct_matched,
        "action_correct_event_recall_vs_full": _ratio(
            action_correct_matched,
            len(reference_events),
        ),
        "action_correct_event_precision_vs_full": action_correct_metrics["precision"],
        "action_correct_event_f1_vs_full": action_correct_metrics["f1"],
        "false_positive_events": false_positive,
        "false_negative_events": false_negative,
        "pre_existing_candidate_events_at_reference_onset": len(
            pre_existing_candidate_events
        ),
        "match_policy": (
            "maximum_cardinality_then_minimum_lag_causal_onset_same_target_within_window"
        ),
        "event_match_window_s": config.resolved_event_match_window_s,
        "precision_vs_full": metrics["precision"],
        "recall_vs_full": metrics["recall"],
        "f1_vs_full": metrics["f1"],
        "matched_signed_onset_lag_s_mean": _mean(signed_onset_lags),
        "matched_signed_onset_lag_s_min": min(signed_onset_lags) if signed_onset_lags else None,
        "matched_signed_onset_lag_s_max": max(signed_onset_lags) if signed_onset_lags else None,
        "generic_alert_deadline_success_vs_full": {
            _deadline_label(deadline): (
                _ratio(
                    sum(0.0 <= lag <= deadline for lag in signed_onset_lags),
                    len(reference_events),
                )
            )
            for deadline in config.reaction_deadlines_s
        },
        "action_correct_deadline_success_vs_full": {
            _deadline_label(deadline): (
                _ratio(
                    sum(0.0 <= lag <= deadline for lag in action_correct_lags),
                    len(reference_events),
                )
            )
            for deadline in config.reaction_deadlines_s
        },
    }


def _same_event_target(
    reference: _ConcernEpisode,
    candidate: _ConcernEpisode,
    config: EvaluationConfig,
) -> bool:
    if reference.location_cxcywh is not None and candidate.location_cxcywh is not None:
        if reference.page_index != candidate.page_index:
            return False
        center_error = math.sqrt(
            (reference.location_cxcywh[0] - candidate.location_cxcywh[0]) ** 2
            + (reference.location_cxcywh[1] - candidate.location_cxcywh[1]) ** 2
        )
        return center_error <= config.pairing_radius
    return reference.participant_key == candidate.participant_key


def _location_from_wire_person(person: Mapping[str, object]) -> tuple[float, float, float, float] | None:
    value = person.get("bbox_xyxy")
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)) or len(value) != 4:
        raise ValueError("bbox_xyxy must be null or a four-value list")
    try:
        box = BBox01(*(float(item) for item in value))
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid bbox_xyxy in Full replay person") from exc
    return box.location_cxcywh


def _center_error_squared(reference: DisplayCue, candidate: DisplayCue) -> float:
    assert reference.location_cxcywh is not None
    assert candidate.location_cxcywh is not None
    return (
        (reference.location_cxcywh[0] - candidate.location_cxcywh[0]) ** 2
        + (reference.location_cxcywh[1] - candidate.location_cxcywh[1]) ** 2
    )


def _is_concern(cue: DisplayCue | None, config: EvaluationConfig) -> bool:
    return cue is not None and cue.action in config.concern_actions


def _binary_metrics(
    true_positive: int,
    false_positive: int,
    false_negative: int,
    true_negative: int,
) -> dict[str, float | None]:
    return {
        "precision": _ratio(true_positive, true_positive + false_positive),
        "recall": _ratio(true_positive, true_positive + false_negative),
        "f1": _ratio(2 * true_positive, 2 * true_positive + false_positive + false_negative),
        "accuracy": _ratio(
            true_positive + true_negative,
            true_positive + false_positive + false_negative + true_negative,
        ),
    }


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _round_optional(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def _per_minute(count: int, duration_s: float | None) -> float | None:
    if duration_s is None or duration_s <= 0.0:
        return None
    return count * 60.0 / duration_s


def _deadline_label(deadline: float) -> str:
    return f"{deadline:g}s"


def _required_string(row: Mapping[str, object], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _display_confidence_percent(row: Mapping[str, object]) -> int | None:
    """Match the integer percentage rendered by SignalRoom's JavaScript UI."""

    if "decision_score" not in row or row.get("decision_score") is None:
        return None
    value = row["decision_score"]
    if isinstance(value, bool):
        raise ValueError("decision_score must be numeric when present")
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("decision_score must be numeric when present") from exc
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("decision_score must be in [0, 1] when present")
    return int(math.floor(score * 100.0 + 0.5))


def _required_int(row: Mapping[str, object], key: str) -> int:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer")
    return value


def _required_bool(row: Mapping[str, object], key: str) -> bool:
    value = row.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _required_nonnegative_float(row: Mapping[str, object], key: str) -> float:
    value = row.get(key)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be numeric") from exc
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{key} must be non-negative and finite")
    return number


def _required_positive_float(row: Mapping[str, object], key: str) -> float:
    number = _required_nonnegative_float(row, key)
    if number <= 0.0:
        raise ValueError(f"{key} must be positive")
    return number
