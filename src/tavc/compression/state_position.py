"""Minimal categorical-state plus configurable position feedback channel.

This module defines a small family of task-facing channels. Every variant
transmits categorical state and normally derives the presenter action from
``STATE_ACTION_MAP``. Policy-aware variants add sparse action and policy
overrides when Live v20's final presenter output differs from that default.
Position can be omitted, represented by one of nine coarse regions, or
represented by configurable center-coordinate bins.

Confidence and freshness remain absent. Explicit clear events and
heartbeat-refreshed TTL leases make replay causal and prevent an evaluator
from supplying an implicit last-value hold.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

from tavc.compression.baselines import PAYLOAD_RATE_SCOPE, encode_full_channel
from tavc.compression.person_state import PersonStateV1, SignalRoomTraceV1
from tavc.compression.replay import (
    COMMON_CLOCK_TIME_TOLERANCE_S,
    DisplayCue,
    ReplayFrame,
    ReplayTimeline,
)
from tavc.compression.state_location import (
    ACTION_SEMANTICS,
    POLICY_SEMANTICS,
    STATE_ACTION_MAP,
)


STATE_POSITION_WIRE_FORMAT_VERSION = "state_position_delta_jsonl_v2"
__all__ = [
    "STATE_POSITION_WIRE_FORMAT_VERSION",
    "StatePositionChannelConfig",
    "decode_state_position_channel",
    "encode_state_position_channel",
    "project_state_position_timeline",
    "replay_state_position_channel",
    "state_position_channel_manifest",
    "summarize_state_position_channel",
]

_POSITION_MODES = frozenset({"none", "coarse_3x3", "quantized_center"})
_UPSERT_REASONS = frozenset(
    {
        "new_cue",
        "state_change",
        "output_change",
        "position_change",
        "page_change",
        "heartbeat",
    }
)
_CLEAR_REASONS = frozenset({"absent", "page_switch"})
_POSITION_SEMANTICS = {
    "none": "position_not_transmitted_or_rendered",
    "coarse_3x3": "row_major_region_code_0_top_left_to_8_bottom_right",
    "quantized_center": "zero_based_xy_center_bin_indices",
}
_MANIFEST_FIELDS = frozenset(
    {
        "record_type",
        "wire_format_version",
        "session_id",
        "model_version",
        "expected_participants",
        "nominal_sample_interval_s",
        "position_mode",
        "quantized_center_bins",
        "heartbeat_interval_s",
        "cue_ttl_s",
        "preserve_output_policy",
        "timebase",
        "same_tick_order",
        "ttl_expiry_boundary",
        "heartbeat_semantics",
        "position_semantics",
        "state_action_map",
        "action_semantics",
        "policy_semantics",
        "confidence_semantics",
        "freshness_semantics",
        "payload_rate_scope",
    }
)
_EVENT_BASE_FIELDS = frozenset(
    {
        "record_type",
        "event_type",
        "reason",
        "sequence",
        "sample_index",
        "session_elapsed_s",
        "participant_key",
        "page_index",
    }
)


@dataclass(frozen=True)
class StatePositionChannelConfig:
    """Transport policy and spatial representation for State+Position.

    ``quantized_center_bins`` is ``(x_bins, y_bins)``.  A single integer is
    accepted as a convenience for a square grid and is normalized to a pair.
    The value is retained in every manifest even when another position mode is
    active, so a config round trip is exact and reproducible.
    """

    position_mode: str = "coarse_3x3"
    quantized_center_bins: tuple[int, int] | int = (8, 8)
    heartbeat_interval_s: float = 5.0
    cue_ttl_s: float = 6.0
    preserve_output_policy: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.position_mode, str)
            or self.position_mode not in _POSITION_MODES
        ):
            raise ValueError(
                "position_mode must be one of: coarse_3x3, none, quantized_center"
            )
        bins = _normalize_bins(self.quantized_center_bins)
        object.__setattr__(self, "quantized_center_bins", bins)
        if not isinstance(self.preserve_output_policy, bool):
            raise ValueError("preserve_output_policy must be a boolean")
        if (
            isinstance(self.heartbeat_interval_s, bool)
            or not isinstance(self.heartbeat_interval_s, (int, float))
            or not math.isfinite(self.heartbeat_interval_s)
            or self.heartbeat_interval_s <= 0.0
        ):
            raise ValueError("heartbeat_interval_s must be positive and finite")
        if (
            isinstance(self.cue_ttl_s, bool)
            or not isinstance(self.cue_ttl_s, (int, float))
            or not math.isfinite(self.cue_ttl_s)
            or self.cue_ttl_s <= self.heartbeat_interval_s
        ):
            raise ValueError(
                "cue_ttl_s must be finite and greater than heartbeat_interval_s"
            )


@dataclass(frozen=True)
class _HeldCue:
    cue: DisplayCue
    refreshed_at_s: float


def state_position_channel_manifest(
    trace: SignalRoomTraceV1,
    config: StatePositionChannelConfig | None = None,
) -> dict[str, object]:
    """Return the complete, deterministic State+Position wire contract."""

    settings = config or StatePositionChannelConfig()
    return {
        "record_type": "manifest",
        "wire_format_version": STATE_POSITION_WIRE_FORMAT_VERSION,
        "session_id": trace.session_id,
        "model_version": trace.model_version,
        "expected_participants": trace.expected_participants,
        "nominal_sample_interval_s": trace.nominal_sample_interval_s,
        "position_mode": settings.position_mode,
        "quantized_center_bins": list(settings.quantized_center_bins),
        "heartbeat_interval_s": settings.heartbeat_interval_s,
        "cue_ttl_s": settings.cue_ttl_s,
        "preserve_output_policy": settings.preserve_output_policy,
        "timebase": "session_elapsed_seconds",
        "same_tick_order": "clear_then_upsert_then_snapshot",
        "ttl_expiry_boundary": "expire_when_lease_age_gte_ttl",
        "heartbeat_semantics": "state_position_and_output_overrides_refresh",
        "position_semantics": _POSITION_SEMANTICS[settings.position_mode],
        "state_action_map": dict(STATE_ACTION_MAP),
        "action_semantics": _action_semantics(settings),
        "policy_semantics": _policy_semantics(settings),
        "confidence_semantics": "not_transmitted_or_rendered",
        "freshness_semantics": "not_transmitted_or_rendered",
        "payload_rate_scope": PAYLOAD_RATE_SCOPE,
    }


def encode_state_position_channel(
    trace: SignalRoomTraceV1,
    config: StatePositionChannelConfig | None = None,
) -> bytes:
    """Encode state and the configured position representation as JSONL."""

    settings = config or StatePositionChannelConfig()
    records: list[dict[str, object]] = [
        state_position_channel_manifest(trace, settings)
    ]
    previous: dict[str, PersonStateV1] = {}
    last_refresh_s: dict[str, float] = {}
    last_transmitted_position: dict[str, object] = {}
    sequence = 0

    for sample in trace.samples:
        current = {person.participant_key: person for person in sample.people}
        for participant_key in sorted(previous.keys() - current.keys()):
            sequence += 1
            prior = previous[participant_key]
            reason = "page_switch" if prior.page_index != sample.page_index else "absent"
            records.append(
                {
                    "record_type": "event",
                    "event_type": "clear",
                    "reason": reason,
                    "sequence": sequence,
                    "sample_index": sample.sample_index,
                    "session_elapsed_s": sample.session_elapsed_s,
                    "participant_key": participant_key,
                    "page_index": prior.page_index,
                }
            )
            last_refresh_s.pop(participant_key, None)
            last_transmitted_position.pop(participant_key, None)

        for participant_key in sorted(current):
            person = current[participant_key]
            position_code = _position_code_from_location(
                person.location_cxcywh,
                settings,
            )
            prior = previous.get(participant_key)
            reason = _upsert_reason(
                prior,
                person,
                last_transmitted_position.get(participant_key),
                position_code,
                settings.position_mode,
                settings.preserve_output_policy,
            )
            if reason is None:
                if (
                    sample.session_elapsed_s - last_refresh_s[participant_key]
                    >= settings.heartbeat_interval_s
                ):
                    reason = "heartbeat"
            if reason is None:
                continue
            sequence += 1
            records.append(
                _upsert_event(
                    person,
                    position_code=position_code,
                    config=settings,
                    reason=reason,
                    sequence=sequence,
                )
            )
            last_refresh_s[participant_key] = sample.session_elapsed_s
            last_transmitted_position[participant_key] = position_code
        previous = current

    lines = [
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        for record in records
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def decode_state_position_channel(
    payload: bytes,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Decode and strictly validate a State+Position event stream."""

    records = _decode_jsonl_records(payload)
    manifest = records[0]
    if manifest.get("record_type") != "manifest":
        raise ValueError("State+Position payload must begin with a manifest")
    if manifest.get("wire_format_version") != STATE_POSITION_WIRE_FORMAT_VERSION:
        raise ValueError("unsupported State+Position wire format")
    _expect_exact_fields(manifest, _MANIFEST_FIELDS, "State+Position manifest")
    config = _manifest_config(manifest)
    _required_string(manifest, "session_id")
    _required_string(manifest, "model_version")
    _required_expected_participants(manifest)
    _required_positive_float(manifest, "nominal_sample_interval_s")
    _require_literal(manifest, "timebase", "session_elapsed_seconds")
    _require_literal(
        manifest,
        "same_tick_order",
        "clear_then_upsert_then_snapshot",
    )
    _require_literal(
        manifest,
        "ttl_expiry_boundary",
        "expire_when_lease_age_gte_ttl",
    )
    _require_literal(
        manifest,
        "heartbeat_semantics",
        "state_position_and_output_overrides_refresh",
    )
    _require_literal(
        manifest,
        "position_semantics",
        _POSITION_SEMANTICS[config.position_mode],
    )
    mapping = manifest.get("state_action_map")
    if not isinstance(mapping, Mapping) or dict(mapping) != STATE_ACTION_MAP:
        raise ValueError("State+Position manifest has an unsupported state_action_map")
    _require_literal(manifest, "action_semantics", _action_semantics(config))
    _require_literal(manifest, "policy_semantics", _policy_semantics(config))
    _require_literal(
        manifest,
        "confidence_semantics",
        "not_transmitted_or_rendered",
    )
    _require_literal(
        manifest,
        "freshness_semantics",
        "not_transmitted_or_rendered",
    )
    _require_literal(manifest, "payload_rate_scope", PAYLOAD_RATE_SCOPE)

    events = records[1:]
    previous_index = 0
    previous_time = -1.0
    prior_phase = -1
    participants_this_sample: set[str] = set()
    for expected_sequence, event in enumerate(events, start=1):
        if event.get("record_type") != "event":
            raise ValueError("all records after the State+Position manifest must be events")
        event_type = _required_string(event, "event_type")
        expected_fields = set(_EVENT_BASE_FIELDS)
        if event_type == "upsert":
            expected_fields.add("state")
            if config.position_mode != "none":
                expected_fields.add("position_code")
            if config.preserve_output_policy:
                if "action_override" in event:
                    expected_fields.add("action_override")
                if "policy_override" in event:
                    expected_fields.add("policy_override")
        _expect_exact_fields(event, frozenset(expected_fields), "State+Position event")
        if _required_int(event, "sequence") != expected_sequence:
            raise ValueError(
                "State+Position sequences must be contiguous and start at 1"
            )
        sample_index = _required_positive_int(event, "sample_index")
        elapsed_s = _required_nonnegative_float(event, "session_elapsed_s")
        if sample_index < previous_index or elapsed_s < previous_time:
            raise ValueError(
                "State+Position events must be in non-decreasing source order"
            )
        if sample_index == previous_index:
            if not math.isclose(
                elapsed_s,
                previous_time,
                rel_tol=0.0,
                abs_tol=COMMON_CLOCK_TIME_TOLERANCE_S,
            ):
                raise ValueError(
                    "State+Position events from one sample must share a timestamp"
                )
        else:
            prior_phase = -1
            participants_this_sample.clear()
        participant_key = _required_string(event, "participant_key")
        if participant_key in participants_this_sample:
            raise ValueError(
                "State+Position permits at most one event per participant per sample"
            )
        participants_this_sample.add(participant_key)
        page_index = _required_positive_int(event, "page_index")
        if page_index < 1:  # pragma: no cover - documented by helper name
            raise ValueError("State+Position page_index must be at least 1")
        reason = _required_string(event, "reason")
        phase = 0 if event_type == "clear" else 1
        if phase < prior_phase:
            raise ValueError(
                "State+Position events at one sample must order clears before upserts"
            )
        prior_phase = phase
        if event_type == "upsert":
            if reason not in _UPSERT_REASONS:
                raise ValueError(
                    f"unsupported State+Position upsert reason: {reason!r}"
                )
            _event_to_cue(event, config)
        elif event_type == "clear":
            if reason not in _CLEAR_REASONS:
                raise ValueError(
                    f"unsupported State+Position clear reason: {reason!r}"
                )
        else:
            raise ValueError(
                f"unsupported State+Position event_type: {event_type!r}"
            )
        previous_index = sample_index
        previous_time = elapsed_s
    return manifest, events


def replay_state_position_channel(
    payload: bytes,
    reference: ReplayTimeline,
) -> ReplayTimeline:
    """Replay State+Position snapshots on the exact Full reference clock."""

    manifest, events = decode_state_position_channel(payload)
    if _required_string(manifest, "session_id") != reference.session_id:
        raise ValueError("State+Position and Full session_id values differ")
    nominal_interval = _required_positive_float(
        manifest,
        "nominal_sample_interval_s",
    )
    if not math.isclose(
        nominal_interval,
        reference.nominal_sample_interval_s,
        rel_tol=0.0,
        abs_tol=COMMON_CLOCK_TIME_TOLERANCE_S,
    ):
        raise ValueError(
            "State+Position and Full nominal sample intervals differ"
        )
    config = _manifest_config(manifest)

    for event in events:
        sample_index = _required_positive_int(event, "sample_index")
        if sample_index > len(reference.frames):
            raise ValueError(
                "State+Position payload contains events beyond the Full replay horizon"
            )
        expected_time = reference.frames[sample_index - 1].tick.elapsed_s
        event_time = _required_nonnegative_float(event, "session_elapsed_s")
        if not math.isclose(
            event_time,
            expected_time,
            rel_tol=0.0,
            abs_tol=COMMON_CLOCK_TIME_TOLERANCE_S,
        ):
            raise ValueError(
                "State+Position event timestamp does not match its Full source tick"
            )

    active: dict[str, _HeldCue] = {}
    event_position = 0
    frames: list[ReplayFrame] = []
    for reference_frame in reference.frames:
        tick = reference_frame.tick
        while (
            event_position < len(events)
            and _required_positive_int(events[event_position], "sample_index")
            == tick.sample_index
        ):
            event = events[event_position]
            participant_key = _required_string(event, "participant_key")
            if event["event_type"] == "clear":
                active.pop(participant_key, None)
            else:
                active[participant_key] = _HeldCue(
                    cue=_event_to_cue(event, config),
                    refreshed_at_s=_required_nonnegative_float(
                        event,
                        "session_elapsed_s",
                    ),
                )
            event_position += 1

        expired = [
            participant_key
            for participant_key, held in active.items()
            if tick.elapsed_s - held.refreshed_at_s >= config.cue_ttl_s
        ]
        for participant_key in expired:
            active.pop(participant_key, None)
        frames.append(
            ReplayFrame(
                tick=tick,
                shown_cues=tuple(active[key].cue for key in sorted(active)),
            )
        )

    if event_position != len(events):
        raise ValueError(
            "State+Position payload contains events beyond the Full replay horizon"
        )
    return ReplayTimeline(
        name=f"state_position_{config.position_mode}",
        session_id=reference.session_id,
        nominal_sample_interval_s=reference.nominal_sample_interval_s,
        frames=tuple(frames),
    )


def project_state_position_timeline(
    timeline: ReplayTimeline,
    config: StatePositionChannelConfig | None = None,
) -> ReplayTimeline:
    """Project Full onto exactly the UI retained by a State+Position mode."""

    settings = config or StatePositionChannelConfig()
    frames: list[ReplayFrame] = []
    for frame in timeline.frames:
        cues: list[DisplayCue] = []
        for cue in frame.shown_cues:
            projected_action = STATE_ACTION_MAP.get(cue.state)
            if projected_action is None:
                raise ValueError("timeline contains an unsupported State+Position state")
            position_code = _position_code_from_location(
                cue.location_cxcywh,
                settings,
            )
            cues.append(
                DisplayCue(
                    participant_key=cue.participant_key,
                    state=cue.state,
                    action=(cue.action if settings.preserve_output_policy else projected_action),
                    policy_status=(
                        cue.policy_status
                        if settings.preserve_output_policy
                        else "show_feedback"
                    ),
                    page_index=cue.page_index,
                    location_cxcywh=_location_from_position_code(
                        position_code,
                        settings,
                    ),
                    visible_now=True,
                    tracking_status="tracked",
                    cue_age_s=0.0,
                    confidence_pct=None,
                )
            )
        frames.append(
            ReplayFrame(
                tick=frame.tick,
                shown_cues=tuple(
                    sorted(cues, key=lambda candidate: candidate.participant_key)
                ),
            )
        )
    return ReplayTimeline(
        name=f"{timeline.name}_state_position_{settings.position_mode}_projection",
        session_id=timeline.session_id,
        nominal_sample_interval_s=timeline.nominal_sample_interval_s,
        frames=tuple(frames),
    )


def summarize_state_position_channel(
    trace: SignalRoomTraceV1,
    payload: bytes | None = None,
    config: StatePositionChannelConfig | None = None,
) -> dict[str, object]:
    """Return counts and the actual UTF-8 JSONL rate for one mode."""

    if payload is None:
        settings = config or StatePositionChannelConfig()
        encoded = encode_state_position_channel(trace, settings)
        manifest, events = decode_state_position_channel(encoded)
    else:
        encoded = payload
        manifest, events = decode_state_position_channel(encoded)
        settings = _manifest_config(manifest)
        if config is not None and settings != config:
            raise ValueError(
                "State+Position summary config does not match encoded manifest"
            )
    _validate_manifest_trace_context(manifest, trace)

    duration_s = trace.rate_duration_s
    payload_bits = len(encoded) * 8
    full_payload_bytes = len(encode_full_channel(trace))
    reasons = Counter(str(event["reason"]) for event in events)
    upserts = sum(event["event_type"] == "upsert" for event in events)
    clears = len(events) - upserts
    position_updates = sum(
        event.get("reason") == "position_change" for event in events
    )
    payload_fraction = len(encoded) / full_payload_bytes if full_payload_bytes else None
    source_states = trace.person_states
    projected_actions = sum(
        person.action != STATE_ACTION_MAP.get(person.state) for person in source_states
    )
    projected_policies = sum(
        person.policy_status != "show_feedback" for person in source_states
    )
    action_override_messages = sum("action_override" in event for event in events)
    policy_override_messages = sum("policy_override" in event for event in events)
    return {
        "channel": "state_position",
        "wire_format_version": STATE_POSITION_WIRE_FORMAT_VERSION,
        "position_mode": settings.position_mode,
        "quantized_center_bins": list(settings.quantized_center_bins),
        "heartbeat_interval_s": settings.heartbeat_interval_s,
        "cue_ttl_s": settings.cue_ttl_s,
        "source_samples": len(trace.samples),
        "source_person_observations": len(trace.person_states),
        "wire_records": len(events) + 1,
        "event_messages": len(events),
        "upsert_messages": upserts,
        "explicit_clear_messages": clears,
        "position_change_messages": position_updates,
        "event_reason_counts": dict(sorted(reasons.items())),
        "rate_duration_s": None if duration_s is None else round(duration_s, 6),
        "rate_duration_convention": "reuse_full_rate_duration",
        "payload_bytes": len(encoded),
        "payload_bits": payload_bits,
        "payload_rate_scope": PAYLOAD_RATE_SCOPE,
        "serialized_payload_bits_per_second": (
            round(payload_bits / duration_s, 6)
            if duration_s is not None and duration_s > 0.0
            else None
        ),
        "event_messages_per_minute": (
            round(len(events) * 60.0 / duration_s, 6)
            if duration_s is not None and duration_s > 0.0
            else None
        ),
        "full_payload_bytes_same_trace": full_payload_bytes,
        "payload_fraction_of_full": (
            round(payload_fraction, 6) if payload_fraction is not None else None
        ),
        "payload_reduction_fraction_vs_full": (
            round(1.0 - payload_fraction, 6)
            if payload_fraction is not None
            else None
        ),
        "state_action_map": dict(STATE_ACTION_MAP),
        "action_semantics": _action_semantics(settings),
        "policy_semantics": _policy_semantics(settings),
        "preserve_output_policy": settings.preserve_output_policy,
        "source_noncanonical_action_observations": projected_actions,
        "source_non_show_policy_observations": projected_policies,
        "source_projected_action_observations": (
            0 if settings.preserve_output_policy else projected_actions
        ),
        "source_projected_policy_observations": (
            0 if settings.preserve_output_policy else projected_policies
        ),
        "action_override_messages": action_override_messages,
        "policy_override_messages": policy_override_messages,
        "position_semantics": _POSITION_SEMANTICS[settings.position_mode],
        "position_center_max_abs_error_xy": _position_error_bound(settings),
        "position_shape_transmitted": False,
        "confidence_transmitted": False,
        "confidence_rendered": False,
        "freshness_transmitted": False,
        "freshness_rendered": False,
        "policy_transmitted": settings.preserve_output_policy,
        "action_transmitted": settings.preserve_output_policy,
    }


def _upsert_reason(
    prior: PersonStateV1 | None,
    current: PersonStateV1,
    last_transmitted_position: object,
    current_position: object,
    position_mode: str,
    preserve_output_policy: bool,
) -> str | None:
    if prior is None:
        return "new_cue"
    if prior.page_index != current.page_index:
        return "page_change"
    if prior.state != current.state:
        return "state_change"
    if preserve_output_policy and (
        prior.action != current.action
        or prior.policy_status != current.policy_status
    ):
        return "output_change"
    if position_mode != "none" and last_transmitted_position != current_position:
        return "position_change"
    return None


def _upsert_event(
    person: PersonStateV1,
    *,
    position_code: object,
    config: StatePositionChannelConfig,
    reason: str,
    sequence: int,
) -> dict[str, object]:
    if reason not in _UPSERT_REASONS:
        raise ValueError(f"unsupported State+Position upsert reason: {reason!r}")
    event: dict[str, object] = {
        "record_type": "event",
        "event_type": "upsert",
        "reason": reason,
        "sequence": sequence,
        "sample_index": person.sample_index,
        "session_elapsed_s": person.session_elapsed_s,
        "participant_key": person.participant_key,
        "page_index": person.page_index,
        "state": person.state,
    }
    if config.preserve_output_policy:
        projected_action = STATE_ACTION_MAP.get(person.state)
        if projected_action is None:
            raise ValueError(f"unsupported State+Position state: {person.state!r}")
        if person.action != projected_action:
            event["action_override"] = person.action
        if person.policy_status != "show_feedback":
            event["policy_override"] = person.policy_status
    if config.position_mode != "none":
        event["position_code"] = _position_code_to_wire(position_code)
    return event


def _event_to_cue(
    event: Mapping[str, object],
    config: StatePositionChannelConfig,
) -> DisplayCue:
    state = _required_string(event, "state")
    action = STATE_ACTION_MAP.get(state)
    if action is None:
        raise ValueError(f"unsupported State+Position state: {state!r}")
    policy_status = "show_feedback"
    if config.preserve_output_policy:
        if "action_override" in event:
            action = _required_string(event, "action_override")
            if action == STATE_ACTION_MAP[state]:
                raise ValueError("State+Position action_override must differ from the state default")
        if "policy_override" in event:
            policy_status = _required_string(event, "policy_override")
            if policy_status == "show_feedback":
                raise ValueError("State+Position policy_override must differ from show_feedback")
    position_code = _event_position_code(event, config)
    return DisplayCue(
        participant_key=_required_string(event, "participant_key"),
        state=state,
        action=action,
        policy_status=policy_status,
        page_index=_required_positive_int(event, "page_index"),
        location_cxcywh=_location_from_position_code(position_code, config),
        visible_now=True,
        tracking_status="tracked",
        cue_age_s=0.0,
        confidence_pct=None,
    )


def _position_code_from_location(
    location_cxcywh: Sequence[float] | None,
    config: StatePositionChannelConfig,
) -> object:
    if config.position_mode == "none" or location_cxcywh is None:
        return None
    if len(location_cxcywh) != 4:
        raise ValueError("position source must contain cx, cy, width, height")
    cx = _required_unit_number(location_cxcywh[0], "position center")
    cy = _required_unit_number(location_cxcywh[1], "position center")
    if config.position_mode == "coarse_3x3":
        x_bin = _quantize_unit(cx, 3)
        y_bin = _quantize_unit(cy, 3)
        return y_bin * 3 + x_bin
    x_bins, y_bins = config.quantized_center_bins
    return (_quantize_unit(cx, x_bins), _quantize_unit(cy, y_bins))


def _event_position_code(
    event: Mapping[str, object],
    config: StatePositionChannelConfig,
) -> object:
    if config.position_mode == "none":
        return None
    value = event.get("position_code")
    if value is None:
        return None
    if config.position_mode == "coarse_3x3":
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 8:
            raise ValueError(
                "State+Position coarse_3x3 position_code must be null or an integer in [0, 8]"
            )
        return value
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes, bytearray))
        or len(value) != 2
    ):
        raise ValueError(
            "State+Position quantized_center position_code must be null or [x_bin, y_bin]"
        )
    x_bin = _plain_int(value[0], "position_code x_bin")
    y_bin = _plain_int(value[1], "position_code y_bin")
    x_bins, y_bins = config.quantized_center_bins
    if not 0 <= x_bin < x_bins or not 0 <= y_bin < y_bins:
        raise ValueError(
            "State+Position quantized_center position_code is outside configured bins"
        )
    return (x_bin, y_bin)


def _location_from_position_code(
    position_code: object,
    config: StatePositionChannelConfig,
) -> tuple[float, float, float, float] | None:
    if position_code is None or config.position_mode == "none":
        return None
    if config.position_mode == "coarse_3x3":
        code = _plain_int(position_code, "coarse position_code")
        x_bin = code % 3
        y_bin = code // 3
        x_bins = y_bins = 3
    else:
        if not isinstance(position_code, tuple) or len(position_code) != 2:
            raise ValueError("invalid internal quantized-center position code")
        x_bin, y_bin = position_code
        x_bins, y_bins = config.quantized_center_bins
    return (
        round((x_bin + 0.5) / x_bins, 6),
        round((y_bin + 0.5) / y_bins, 6),
        round(1.0 / x_bins, 6),
        round(1.0 / y_bins, 6),
    )


def _position_code_to_wire(position_code: object) -> object:
    if isinstance(position_code, tuple):
        return list(position_code)
    return position_code


def _quantize_unit(value: float, bins: int) -> int:
    return min(int(math.floor(value * bins)), bins - 1)


def _position_error_bound(
    config: StatePositionChannelConfig,
) -> list[float] | None:
    if config.position_mode == "none":
        return None
    if config.position_mode == "coarse_3x3":
        x_bins = y_bins = 3
    else:
        x_bins, y_bins = config.quantized_center_bins
    return [round(0.5 / x_bins, 6), round(0.5 / y_bins, 6)]


def _manifest_config(manifest: Mapping[str, object]) -> StatePositionChannelConfig:
    mode = _required_string(manifest, "position_mode")
    bins = manifest.get("quantized_center_bins")
    if (
        not isinstance(bins, Sequence)
        or isinstance(bins, (str, bytes, bytearray))
        or len(bins) != 2
    ):
        raise ValueError("quantized_center_bins must be [x_bins, y_bins]")
    return StatePositionChannelConfig(
        position_mode=mode,
        quantized_center_bins=(
            _plain_int(bins[0], "quantized_center_bins x"),
            _plain_int(bins[1], "quantized_center_bins y"),
        ),
        heartbeat_interval_s=_required_positive_float(
            manifest,
            "heartbeat_interval_s",
        ),
        cue_ttl_s=_required_positive_float(manifest, "cue_ttl_s"),
        preserve_output_policy=_required_bool(manifest, "preserve_output_policy"),
    )


def _action_semantics(config: StatePositionChannelConfig) -> str:
    if config.preserve_output_policy:
        return "derived_from_state_with_sparse_action_override"
    return ACTION_SEMANTICS


def _policy_semantics(config: StatePositionChannelConfig) -> str:
    if config.preserve_output_policy:
        return "show_feedback_with_sparse_policy_override"
    return POLICY_SEMANTICS


def _validate_manifest_trace_context(
    manifest: Mapping[str, object],
    trace: SignalRoomTraceV1,
) -> None:
    if _required_string(manifest, "session_id") != trace.session_id:
        raise ValueError("State+Position summary payload session_id differs from trace")
    if _required_string(manifest, "model_version") != trace.model_version:
        raise ValueError("State+Position summary payload model_version differs from trace")
    if manifest.get("expected_participants") != trace.expected_participants:
        raise ValueError(
            "State+Position summary expected_participants differs from trace"
        )
    if not math.isclose(
        _required_positive_float(manifest, "nominal_sample_interval_s"),
        trace.nominal_sample_interval_s,
        rel_tol=0.0,
        abs_tol=COMMON_CLOCK_TIME_TOLERANCE_S,
    ):
        raise ValueError(
            "State+Position summary nominal sample interval differs from trace"
        )


def _decode_jsonl_records(payload: bytes) -> list[dict[str, object]]:
    if not isinstance(payload, bytes):
        raise ValueError("State+Position payload must be bytes")
    if not payload:
        raise ValueError("State+Position payload must not be empty")
    if not payload.endswith(b"\n"):
        raise ValueError("State+Position JSONL payload must end with a newline")
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("State+Position payload must be valid UTF-8") from exc
    lines = text.splitlines()
    if not lines:
        raise ValueError("State+Position payload must not be empty")
    records: list[dict[str, object]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(
                f"State+Position payload contains a blank line at line {line_number}"
            )
        try:
            value = json.loads(
                line,
                object_pairs_hook=_object_without_duplicate_keys,
                parse_constant=_reject_nonfinite_json_constant,
            )
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"invalid State+Position payload JSON at line {line_number}: {exc.msg}"
            ) from exc
        except ValueError as exc:
            raise ValueError(
                f"invalid State+Position payload JSON at line {line_number}: {exc}"
            ) from exc
        if not isinstance(value, Mapping):
            raise ValueError(
                f"State+Position payload line {line_number} must be an object"
            )
        records.append(dict(value))
    return records


def _object_without_duplicate_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate object key: {key!r}")
        result[key] = value
    return result


def _reject_nonfinite_json_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON number: {value}")


def _expect_exact_fields(
    row: Mapping[str, object],
    expected: frozenset[str],
    label: str,
) -> None:
    actual = set(row)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        details: list[str] = []
        if missing:
            details.append("missing fields: " + ", ".join(missing))
        if unexpected:
            details.append("unexpected fields: " + ", ".join(unexpected))
        raise ValueError(f"{label} has " + "; ".join(details))


def _require_literal(
    row: Mapping[str, object],
    key: str,
    expected: object,
) -> None:
    if row.get(key) != expected:
        raise ValueError(f"{key} must equal {expected!r}")


def _required_expected_participants(row: Mapping[str, object]) -> int | None:
    value = row.get("expected_participants")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("expected_participants must be null or a positive integer")
    return value


def _required_string(row: Mapping[str, object], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _required_bool(row: Mapping[str, object], key: str) -> bool:
    value = row.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _plain_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _required_int(row: Mapping[str, object], key: str) -> int:
    return _plain_int(row.get(key), key)


def _required_positive_int(row: Mapping[str, object], key: str) -> int:
    value = _required_int(row, key)
    if value < 1:
        raise ValueError(f"{key} must be at least 1")
    return value


def _required_nonnegative_float(row: Mapping[str, object], key: str) -> float:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{key} must be non-negative and finite")
    return number


def _required_positive_float(row: Mapping[str, object], key: str) -> float:
    value = _required_nonnegative_float(row, key)
    if value <= 0.0:
        raise ValueError(f"{key} must be positive")
    return value


def _required_unit_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} values must be numeric")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{label} values must be finite and in [0, 1]")
    return number


def _normalize_bins(value: tuple[int, int] | int) -> tuple[int, int]:
    if isinstance(value, bool):
        raise ValueError("quantized_center_bins must contain positive integers")
    if isinstance(value, int):
        values: Sequence[object] = (value, value)
    elif (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) == 2
    ):
        values = value
    else:
        raise ValueError(
            "quantized_center_bins must be an integer or an (x_bins, y_bins) pair"
        )
    x_bins = _plain_int(values[0], "quantized_center_bins x")
    y_bins = _plain_int(values[1], "quantized_center_bins y")
    if not 1 <= x_bins <= 65535 or not 1 <= y_bins <= 65535:
        raise ValueError("quantized_center_bins values must be in [1, 65535]")
    return (x_bins, y_bins)
