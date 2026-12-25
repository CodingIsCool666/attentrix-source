"""Minimal categorical-state plus location feedback channel.

The State+Location candidate deliberately removes rendered confidence,
freshness, and repeated action/policy fields.  It transmits a categorical
state and normalized bounding box only when the state or materially useful
location changes, plus a heartbeat lease and explicit clears.  The presenter
action is derived from a fixed state/action mapping. Source action or policy
differences are intentionally projected and reported as distortion.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

from tavc.compression.baselines import PAYLOAD_RATE_SCOPE, encode_full_channel
from tavc.compression.person_state import BBox01, PersonStateV1, SignalRoomTraceV1
from tavc.compression.replay import (
    COMMON_CLOCK_TIME_TOLERANCE_S,
    DisplayCue,
    ReplayFrame,
    ReplayTimeline,
)


STATE_LOCATION_WIRE_FORMAT_VERSION = "state_location_delta_jsonl_v2"
ACTION_SEMANTICS = "not_transmitted_decoder_derives_from_state_action_map"
POLICY_SEMANTICS = "not_transmitted_decoder_projects_show_feedback"
STATE_ACTION_MAP = {
    "low_re_engage": "re_engage",
    "confused": "clarify",
    "engaged": "continue",
    "highly_engaged": "deepen",
}
STATE_LOCATION_UPSERT_REASONS = frozenset(
    {"new_cue", "state_change", "location_change", "page_change", "heartbeat"}
)
STATE_LOCATION_CLEAR_REASONS = frozenset({"absent", "page_switch"})
STATE_LOCATION_OMITTED_EVENT_FIELDS = frozenset(
    {
        "action",
        "policy_status",
        "confidence_pct",
        "visible_now",
        "tracking_status",
        "cue_age_s",
    }
)


@dataclass(frozen=True)
class StateLocationChannelConfig:
    """Fixed transport and spatial-distortion policy for State+Location."""

    heartbeat_interval_s: float = 5.0
    cue_ttl_s: float = 6.0
    location_refresh_center_radius: float = 0.05

    def __post_init__(self) -> None:
        if not math.isfinite(self.heartbeat_interval_s) or self.heartbeat_interval_s <= 0.0:
            raise ValueError("heartbeat_interval_s must be positive and finite")
        if not math.isfinite(self.cue_ttl_s) or self.cue_ttl_s <= self.heartbeat_interval_s:
            raise ValueError("cue_ttl_s must be finite and greater than heartbeat_interval_s")
        if (
            not math.isfinite(self.location_refresh_center_radius)
            or self.location_refresh_center_radius < 0.0
        ):
            raise ValueError("location_refresh_center_radius must be non-negative and finite")


@dataclass(frozen=True)
class _HeldCue:
    cue: DisplayCue
    refreshed_at_s: float


def state_location_channel_manifest(
    trace: SignalRoomTraceV1,
    config: StateLocationChannelConfig | None = None,
) -> dict[str, object]:
    settings = config or StateLocationChannelConfig()
    return {
        "record_type": "manifest",
        "wire_format_version": STATE_LOCATION_WIRE_FORMAT_VERSION,
        "session_id": trace.session_id,
        "model_version": trace.model_version,
        "expected_participants": trace.expected_participants,
        "nominal_sample_interval_s": trace.nominal_sample_interval_s,
        "heartbeat_interval_s": settings.heartbeat_interval_s,
        "cue_ttl_s": settings.cue_ttl_s,
        "location_refresh_center_radius": settings.location_refresh_center_radius,
        "timebase": "session_elapsed_seconds",
        "same_tick_order": "clear_then_upsert_then_snapshot",
        "ttl_expiry_boundary": "expire_when_lease_age_gte_ttl",
        "heartbeat_semantics": "state_and_bbox_refresh",
        "location_semantics": "exact_bbox_at_event_then_held",
        "location_refresh_rule": "center_distance_from_last_transmission_gt_radius",
        "location_shape_error_bounded": False,
        "state_action_map": dict(STATE_ACTION_MAP),
        "action_semantics": ACTION_SEMANTICS,
        "policy_semantics": POLICY_SEMANTICS,
        "confidence_semantics": "not_transmitted_or_rendered",
        "freshness_semantics": "not_transmitted_or_rendered",
        "payload_rate_scope": PAYLOAD_RATE_SCOPE,
    }


def encode_state_location_channel(
    trace: SignalRoomTraceV1,
    config: StateLocationChannelConfig | None = None,
) -> bytes:
    """Encode categorical state and event-held location with a lease."""

    settings = config or StateLocationChannelConfig()
    records: list[dict[str, object]] = [state_location_channel_manifest(trace, settings)]
    previous: dict[str, PersonStateV1] = {}
    last_refresh_s: dict[str, float] = {}
    last_transmitted_bbox: dict[str, BBox01 | None] = {}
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
            last_transmitted_bbox.pop(participant_key, None)

        for participant_key in sorted(current):
            person = current[participant_key]
            prior = previous.get(participant_key)
            reason = _upsert_reason(
                prior,
                person,
                last_transmitted_bbox.get(participant_key),
                settings.location_refresh_center_radius,
            )
            if reason is None:
                last_refresh = last_refresh_s[participant_key]
                if sample.session_elapsed_s - last_refresh >= settings.heartbeat_interval_s:
                    reason = "heartbeat"
            if reason is None:
                continue
            sequence += 1
            records.append(_upsert_event(person, reason=reason, sequence=sequence))
            last_refresh_s[participant_key] = sample.session_elapsed_s
            last_transmitted_bbox[participant_key] = person.bbox
        previous = current

    lines = [
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        for record in records
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def decode_state_location_channel(
    payload: bytes,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Decode and structurally validate a State+Location event stream."""

    records: list[dict[str, object]] = []
    for line_number, line in enumerate(payload.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"invalid State+Location payload JSON at line {line_number}: {exc.msg}"
            ) from exc
        if not isinstance(value, Mapping):
            raise ValueError(f"State+Location payload line {line_number} must be an object")
        records.append(dict(value))
    if not records or records[0].get("record_type") != "manifest":
        raise ValueError("State+Location payload must begin with a manifest")
    manifest = records[0]
    if manifest.get("wire_format_version") != STATE_LOCATION_WIRE_FORMAT_VERSION:
        raise ValueError("unsupported State+Location wire format")
    _manifest_config(manifest)
    _required_string(manifest, "session_id")
    _required_positive_float(manifest, "nominal_sample_interval_s")
    mapping = manifest.get("state_action_map")
    if not isinstance(mapping, Mapping) or dict(mapping) != STATE_ACTION_MAP:
        raise ValueError("State+Location manifest has an unsupported state_action_map")
    if manifest.get("action_semantics") != ACTION_SEMANTICS:
        raise ValueError("State+Location action semantics must be explicit")
    if manifest.get("policy_semantics") != POLICY_SEMANTICS:
        raise ValueError("State+Location policy semantics must be explicit")
    if manifest.get("confidence_semantics") != "not_transmitted_or_rendered":
        raise ValueError("State+Location confidence semantics must be explicit")
    if manifest.get("freshness_semantics") != "not_transmitted_or_rendered":
        raise ValueError("State+Location freshness semantics must be explicit")

    events = records[1:]
    previous_index = 0
    previous_time = -1.0
    for expected_sequence, event in enumerate(events, start=1):
        if event.get("record_type") != "event":
            raise ValueError("all records after the State+Location manifest must be events")
        if _required_int(event, "sequence") != expected_sequence:
            raise ValueError("State+Location sequences must be contiguous and start at 1")
        sample_index = _required_int(event, "sample_index")
        elapsed_s = _required_nonnegative_float(event, "session_elapsed_s")
        if sample_index < previous_index or elapsed_s < previous_time:
            raise ValueError("State+Location events must be in non-decreasing source order")
        if sample_index == previous_index and not math.isclose(
            elapsed_s,
            previous_time,
            rel_tol=0.0,
            abs_tol=COMMON_CLOCK_TIME_TOLERANCE_S,
        ):
            raise ValueError("State+Location events from one sample must share a timestamp")
        _required_string(event, "participant_key")
        page_index = _required_int(event, "page_index")
        if page_index < 1:
            raise ValueError("State+Location page_index must be at least 1")
        reason = _required_string(event, "reason")
        event_type = _required_string(event, "event_type")
        omitted = STATE_LOCATION_OMITTED_EVENT_FIELDS.intersection(event)
        if omitted:
            raise ValueError(
                "State+Location event contains omitted feedback fields: "
                + ", ".join(sorted(omitted))
            )
        if event_type == "upsert":
            if reason not in STATE_LOCATION_UPSERT_REASONS:
                raise ValueError(f"unsupported State+Location upsert reason: {reason!r}")
            _event_to_cue(event)
        elif event_type == "clear":
            if reason not in STATE_LOCATION_CLEAR_REASONS:
                raise ValueError(f"unsupported State+Location clear reason: {reason!r}")
        else:
            raise ValueError(f"unsupported State+Location event_type: {event_type!r}")
        previous_index = sample_index
        previous_time = elapsed_s
    return manifest, events


def replay_state_location_channel(
    payload: bytes,
    reference: ReplayTimeline,
) -> ReplayTimeline:
    """Reconstruct the minimal cue at every tick on the Full clock."""

    manifest, events = decode_state_location_channel(payload)
    if _required_string(manifest, "session_id") != reference.session_id:
        raise ValueError("State+Location and Full session_id values differ")
    nominal_interval = _required_positive_float(manifest, "nominal_sample_interval_s")
    if not math.isclose(
        nominal_interval,
        reference.nominal_sample_interval_s,
        rel_tol=0.0,
        abs_tol=COMMON_CLOCK_TIME_TOLERANCE_S,
    ):
        raise ValueError("State+Location and Full nominal sample intervals differ")
    config = _manifest_config(manifest)
    active: dict[str, _HeldCue] = {}
    event_position = 0
    frames: list[ReplayFrame] = []

    for reference_frame in reference.frames:
        tick = reference_frame.tick
        while event_position < len(events):
            event = events[event_position]
            event_time = _required_nonnegative_float(event, "session_elapsed_s")
            if event_time > tick.elapsed_s + COMMON_CLOCK_TIME_TOLERANCE_S:
                break
            if _required_int(event, "sample_index") > tick.sample_index:
                raise ValueError("State+Location event source index is ahead of its replay time")
            participant_key = _required_string(event, "participant_key")
            if event["event_type"] == "clear":
                active.pop(participant_key, None)
            else:
                active[participant_key] = _HeldCue(
                    cue=_event_to_cue(event),
                    refreshed_at_s=event_time,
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
        raise ValueError("State+Location payload contains events beyond the Full replay horizon")
    return ReplayTimeline(
        name="state_location",
        session_id=reference.session_id,
        nominal_sample_interval_s=reference.nominal_sample_interval_s,
        frames=tuple(frames),
    )


def project_state_location_timeline(timeline: ReplayTimeline) -> ReplayTimeline:
    """Project a timeline onto the UI fields retained by State+Location.

    This projection is for the task-facing comparison only.  Raw Full-relative
    diagnostics must still be reported to expose confidence/freshness coverage
    lost by the candidate.
    """

    frames: list[ReplayFrame] = []
    for frame in timeline.frames:
        cues: list[DisplayCue] = []
        for cue in frame.shown_cues:
            expected_action = STATE_ACTION_MAP.get(cue.state)
            if expected_action is None:
                raise ValueError("timeline contains an unsupported State+Location state")
            cues.append(
                DisplayCue(
                    participant_key=cue.participant_key,
                    state=cue.state,
                    action=expected_action,
                    policy_status="show_feedback",
                    page_index=cue.page_index,
                    location_cxcywh=cue.location_cxcywh,
                    visible_now=True,
                    tracking_status="tracked",
                    cue_age_s=0.0,
                    confidence_pct=None,
                )
            )
        frames.append(ReplayFrame(tick=frame.tick, shown_cues=tuple(cues)))
    return ReplayTimeline(
        name=f"{timeline.name}_state_location_projection",
        session_id=timeline.session_id,
        nominal_sample_interval_s=timeline.nominal_sample_interval_s,
        frames=tuple(frames),
    )


def summarize_state_location_channel(
    trace: SignalRoomTraceV1,
    payload: bytes | None = None,
    config: StateLocationChannelConfig | None = None,
) -> dict[str, object]:
    """Return actual event-wire rate and explicit field-omission metadata."""

    settings = config or StateLocationChannelConfig()
    encoded = encode_state_location_channel(trace, settings) if payload is None else payload
    manifest, events = decode_state_location_channel(encoded)
    manifest_settings = _manifest_config(manifest)
    if manifest_settings != settings:
        raise ValueError("State+Location summary config does not match encoded manifest")
    duration_s = trace.rate_duration_s
    payload_bits = len(encoded) * 8
    full_payload_bytes = len(encode_full_channel(trace))
    reasons = Counter(str(event["reason"]) for event in events)
    upserts = sum(event["event_type"] == "upsert" for event in events)
    clears = len(events) - upserts
    payload_fraction = len(encoded) / full_payload_bytes if full_payload_bytes else None
    source_states = trace.person_states
    projected_actions = sum(
        person.action != STATE_ACTION_MAP.get(person.state) for person in source_states
    )
    projected_policies = sum(
        person.policy_status != "show_feedback" for person in source_states
    )
    return {
        "channel": "state_location",
        "wire_format_version": STATE_LOCATION_WIRE_FORMAT_VERSION,
        "heartbeat_interval_s": settings.heartbeat_interval_s,
        "cue_ttl_s": settings.cue_ttl_s,
        "location_refresh_center_radius": settings.location_refresh_center_radius,
        "source_samples": len(trace.samples),
        "source_person_observations": len(trace.person_states),
        "wire_records": len(events) + 1,
        "event_messages": len(events),
        "upsert_messages": upserts,
        "explicit_clear_messages": clears,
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
            round(1.0 - payload_fraction, 6) if payload_fraction is not None else None
        ),
        "state_action_map": dict(STATE_ACTION_MAP),
        "action_semantics": ACTION_SEMANTICS,
        "policy_semantics": POLICY_SEMANTICS,
        "source_projected_action_observations": projected_actions,
        "source_projected_policy_observations": projected_policies,
        "location_semantics": "exact_at_event_then_held",
        "location_shape_error_bounded": False,
        "confidence_transmitted": False,
        "confidence_rendered": False,
        "freshness_transmitted": False,
        "freshness_rendered": False,
        "action_transmitted": False,
        "policy_transmitted": False,
    }


def _upsert_reason(
    prior: PersonStateV1 | None,
    current: PersonStateV1,
    last_transmitted_bbox: BBox01 | None,
    location_radius: float,
) -> str | None:
    if prior is None:
        return "new_cue"
    if prior.page_index != current.page_index:
        return "page_change"
    if prior.state != current.state:
        return "state_change"
    if _location_changed(last_transmitted_bbox, current.bbox, location_radius):
        return "location_change"
    return None


def _location_changed(
    prior: BBox01 | None,
    current: BBox01 | None,
    radius: float,
) -> bool:
    if prior is None or current is None:
        return prior is not current
    prior_cx, prior_cy, _prior_width, _prior_height = prior.location_cxcywh
    current_cx, current_cy, _current_width, _current_height = current.location_cxcywh
    return math.hypot(current_cx - prior_cx, current_cy - prior_cy) > radius


def _upsert_event(
    person: PersonStateV1,
    *,
    reason: str,
    sequence: int,
) -> dict[str, object]:
    if reason not in STATE_LOCATION_UPSERT_REASONS:
        raise ValueError(f"unsupported State+Location upsert reason: {reason!r}")
    return {
        "record_type": "event",
        "event_type": "upsert",
        "reason": reason,
        "sequence": sequence,
        "sample_index": person.sample_index,
        "session_elapsed_s": person.session_elapsed_s,
        "participant_key": person.participant_key,
        "page_index": person.page_index,
        "state": person.state,
        "bbox_xyxy": None if person.bbox is None else person.bbox.as_list(),
    }


def _event_to_cue(event: Mapping[str, object]) -> DisplayCue:
    bbox_value = event.get("bbox_xyxy")
    location = None
    if bbox_value is not None:
        if (
            not isinstance(bbox_value, Sequence)
            or isinstance(bbox_value, (str, bytes, bytearray))
            or len(bbox_value) != 4
        ):
            raise ValueError("State+Location bbox_xyxy must be null or four values")
        values = tuple(_required_unit_number(value, "bbox_xyxy") for value in bbox_value)
        left, top, right, bottom = values
        if right < left or bottom < top:
            raise ValueError("State+Location bbox right/bottom must not precede left/top")
        location = (
            round((left + right) / 2.0, 6),
            round((top + bottom) / 2.0, 6),
            round(right - left, 6),
            round(bottom - top, 6),
        )
    state = _required_string(event, "state")
    action = STATE_ACTION_MAP.get(state)
    if action is None:
        raise ValueError(f"unsupported State+Location state: {state!r}")
    return DisplayCue(
        participant_key=_required_string(event, "participant_key"),
        state=state,
        action=action,
        policy_status="show_feedback",
        page_index=_required_int(event, "page_index"),
        location_cxcywh=location,
        visible_now=True,
        tracking_status="tracked",
        cue_age_s=0.0,
        confidence_pct=None,
    )


def _manifest_config(manifest: Mapping[str, object]) -> StateLocationChannelConfig:
    return StateLocationChannelConfig(
        heartbeat_interval_s=_required_positive_float(manifest, "heartbeat_interval_s"),
        cue_ttl_s=_required_positive_float(manifest, "cue_ttl_s"),
        location_refresh_center_radius=_required_nonnegative_float(
            manifest, "location_refresh_center_radius"
        ),
    )


def _required_string(row: Mapping[str, object], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _required_int(row: Mapping[str, object], key: str) -> int:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer")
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
    value = _required_nonnegative_float(row, key)
    if value <= 0.0:
        raise ValueError(f"{key} must be positive")
    return value


def _required_unit_number(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} values must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} values must be numeric") from exc
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{label} values must be in [0, 1]")
    return number
