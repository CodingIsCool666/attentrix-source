"""Event-coded semantic feedback with heartbeat, TTL, and explicit clears.

Delta transmits the cue fields that SignalRoom actually renders instead of a
complete person snapshot at every source tick.  Location is refreshed whenever
visible content changes and on each heartbeat, then held between messages.
The held-location error is therefore measured rather than hidden.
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
    ReplayTick,
    ReplayTimeline,
)


DELTA_WIRE_FORMAT_VERSION = "delta_semantic_jsonl_v1"
DELTA_EVENT_REASONS = frozenset(
    {"new_cue", "semantic_change", "freshness_change", "page_change", "heartbeat"}
)


@dataclass(frozen=True)
class DeltaChannelConfig:
    """Fixed transport policy for one Delta candidate."""

    heartbeat_interval_s: float = 5.0
    cue_ttl_s: float = 6.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.heartbeat_interval_s) or self.heartbeat_interval_s <= 0.0:
            raise ValueError("heartbeat_interval_s must be positive and finite")
        if not math.isfinite(self.cue_ttl_s) or self.cue_ttl_s <= self.heartbeat_interval_s:
            raise ValueError("cue_ttl_s must be finite and greater than heartbeat_interval_s")


@dataclass(frozen=True)
class _HeldCue:
    cue: DisplayCue
    refreshed_at_s: float


def delta_channel_manifest(
    trace: SignalRoomTraceV1,
    config: DeltaChannelConfig | None = None,
) -> dict[str, object]:
    settings = config or DeltaChannelConfig()
    return {
        "record_type": "manifest",
        "wire_format_version": DELTA_WIRE_FORMAT_VERSION,
        "session_id": trace.session_id,
        "model_version": trace.model_version,
        "expected_participants": trace.expected_participants,
        "nominal_sample_interval_s": trace.nominal_sample_interval_s,
        "heartbeat_interval_s": settings.heartbeat_interval_s,
        "cue_ttl_s": settings.cue_ttl_s,
        "timebase": "session_elapsed_seconds",
        "same_tick_order": "clear_then_upsert_then_snapshot",
        "ttl_expiry_boundary": "expire_when_lease_age_gte_ttl",
        "heartbeat_semantics": "full_cue_refresh",
        "location_semantics": "exact_bbox_at_event_then_held",
        "confidence_semantics": "integer_percentage_as_rendered_by_signalroom",
        "payload_rate_scope": PAYLOAD_RATE_SCOPE,
    }


def encode_delta_channel(
    trace: SignalRoomTraceV1,
    config: DeltaChannelConfig | None = None,
) -> bytes:
    """Encode causal per-person changes plus periodic full-cue heartbeats."""

    settings = config or DeltaChannelConfig()
    records: list[dict[str, object]] = [delta_channel_manifest(trace, settings)]
    previous: dict[str, PersonStateV1] = {}
    last_refresh_s: dict[str, float] = {}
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

        for participant_key in sorted(current):
            person = current[participant_key]
            prior = previous.get(participant_key)
            reason = _upsert_reason(prior, person)
            if reason is None:
                last_refresh = last_refresh_s[participant_key]
                if (
                    sample.session_elapsed_s - last_refresh
                    >= settings.heartbeat_interval_s
                ):
                    reason = "heartbeat"
            if reason is None:
                continue
            sequence += 1
            records.append(
                _upsert_event(
                    person,
                    reason=reason,
                    sequence=sequence,
                )
            )
            last_refresh_s[participant_key] = sample.session_elapsed_s
        previous = current

    lines = [
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        for record in records
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def decode_delta_channel(payload: bytes) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Decode and structurally validate a Delta event stream."""

    records: list[dict[str, object]] = []
    for line_number, line in enumerate(payload.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid Delta payload JSON at line {line_number}: {exc.msg}") from exc
        if not isinstance(value, Mapping):
            raise ValueError(f"Delta payload line {line_number} must be an object")
        records.append(dict(value))
    if not records or records[0].get("record_type") != "manifest":
        raise ValueError("Delta payload must begin with a manifest")
    manifest = records[0]
    if manifest.get("wire_format_version") != DELTA_WIRE_FORMAT_VERSION:
        raise ValueError("unsupported Delta wire format")
    _manifest_config(manifest)
    _required_string(manifest, "session_id")
    _required_positive_float(manifest, "nominal_sample_interval_s")

    events = records[1:]
    previous_index = 0
    previous_time = -1.0
    for expected_sequence, event in enumerate(events, start=1):
        if event.get("record_type") != "event":
            raise ValueError("all records after the Delta manifest must be events")
        if _required_int(event, "sequence") != expected_sequence:
            raise ValueError("Delta event sequence values must be contiguous and start at 1")
        sample_index = _required_int(event, "sample_index")
        elapsed_s = _required_nonnegative_float(event, "session_elapsed_s")
        if sample_index < previous_index or elapsed_s < previous_time:
            raise ValueError("Delta events must be in non-decreasing source order")
        if sample_index == previous_index and not math.isclose(
            elapsed_s,
            previous_time,
            rel_tol=0.0,
            abs_tol=COMMON_CLOCK_TIME_TOLERANCE_S,
        ):
            raise ValueError("Delta events from one sample must share a timestamp")
        participant_key = _required_string(event, "participant_key")
        event_type = _required_string(event, "event_type")
        _required_string(event, "reason")
        if event_type == "upsert":
            _event_to_cue(event)
        elif event_type != "clear":
            raise ValueError(f"unsupported Delta event_type: {event_type!r}")
        if not participant_key:
            raise ValueError("Delta participant_key must not be empty")
        previous_index = sample_index
        previous_time = elapsed_s
    return manifest, events


def replay_delta_channel(payload: bytes, reference: ReplayTimeline) -> ReplayTimeline:
    """Reconstruct Delta on every Full query tick without implicit evaluator hold."""

    manifest, events = decode_delta_channel(payload)
    if _required_string(manifest, "session_id") != reference.session_id:
        raise ValueError("Delta and Full session_id values differ")
    nominal_interval = _required_positive_float(manifest, "nominal_sample_interval_s")
    if not math.isclose(
        nominal_interval,
        reference.nominal_sample_interval_s,
        rel_tol=0.0,
        abs_tol=COMMON_CLOCK_TIME_TOLERANCE_S,
    ):
        raise ValueError("Delta and Full nominal sample intervals differ")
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
                raise ValueError("Delta event source index is ahead of its replay time")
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

        cues = tuple(
            _cue_at_time(active[key], tick.elapsed_s)
            for key in sorted(active)
        )
        frames.append(ReplayFrame(tick=tick, shown_cues=cues))

    if event_position != len(events):
        raise ValueError("Delta payload contains events beyond the Full replay horizon")
    return ReplayTimeline(
        name="delta",
        session_id=reference.session_id,
        nominal_sample_interval_s=reference.nominal_sample_interval_s,
        frames=tuple(frames),
    )


def summarize_delta_channel(
    trace: SignalRoomTraceV1,
    payload: bytes | None = None,
    config: DeltaChannelConfig | None = None,
) -> dict[str, object]:
    """Return reproducible wire-rate and message-count statistics."""

    settings = config or DeltaChannelConfig()
    encoded = encode_delta_channel(trace, settings) if payload is None else payload
    manifest, events = decode_delta_channel(encoded)
    manifest_settings = _manifest_config(manifest)
    if manifest_settings != settings:
        raise ValueError("Delta summary config does not match the encoded manifest")
    duration_s = trace.rate_duration_s
    payload_bits = len(encoded) * 8
    full_payload_bytes = len(encode_full_channel(trace))
    reasons = Counter(str(event["reason"]) for event in events)
    upserts = sum(event["event_type"] == "upsert" for event in events)
    clears = len(events) - upserts
    payload_fraction = len(encoded) / full_payload_bytes if full_payload_bytes else None
    return {
        "channel": "delta",
        "wire_format_version": DELTA_WIRE_FORMAT_VERSION,
        "heartbeat_interval_s": settings.heartbeat_interval_s,
        "cue_ttl_s": settings.cue_ttl_s,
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
        "location_semantics": "exact_at_event_then_held",
        "confidence_semantics": "integer_percentage_as_rendered",
    }


def _upsert_reason(prior: PersonStateV1 | None, current: PersonStateV1) -> str | None:
    if prior is None:
        return "new_cue"
    if prior.page_index != current.page_index:
        return "page_change"
    prior_semantic = (
        prior.state,
        prior.action,
        prior.policy_status,
        _display_confidence_percent(prior.decision_score),
    )
    current_semantic = (
        current.state,
        current.action,
        current.policy_status,
        _display_confidence_percent(current.decision_score),
    )
    if prior_semantic != current_semantic:
        return "semantic_change"
    if (prior.visible_now, prior.tracking_status) != (
        current.visible_now,
        current.tracking_status,
    ):
        return "freshness_change"
    return None


def _upsert_event(
    person: PersonStateV1,
    *,
    reason: str,
    sequence: int,
) -> dict[str, object]:
    if reason not in DELTA_EVENT_REASONS:
        raise ValueError(f"unsupported Delta upsert reason: {reason!r}")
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
        "action": person.action,
        "policy_status": person.policy_status,
        "confidence_pct": _display_confidence_percent(person.decision_score),
        "visible_now": person.visible_now,
        "tracking_status": person.tracking_status,
        "cue_age_s": person.cue_age_s,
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
            raise ValueError("Delta bbox_xyxy must be null or four values")
        values = tuple(_required_unit_number(value, "bbox_xyxy") for value in bbox_value)
        left, top, right, bottom = values
        if right < left or bottom < top:
            raise ValueError("Delta bbox right/bottom must not precede left/top")
        location = (
            round((left + right) / 2.0, 6),
            round((top + bottom) / 2.0, 6),
            round(right - left, 6),
            round(bottom - top, 6),
        )
    confidence = _required_int(event, "confidence_pct")
    return DisplayCue(
        participant_key=_required_string(event, "participant_key"),
        state=_required_string(event, "state"),
        action=_required_string(event, "action"),
        policy_status=_required_string(event, "policy_status"),
        page_index=_required_int(event, "page_index"),
        location_cxcywh=location,
        visible_now=_required_bool(event, "visible_now"),
        tracking_status=_required_string(event, "tracking_status"),
        cue_age_s=_required_nonnegative_float(event, "cue_age_s"),
        confidence_pct=confidence,
    )


def _cue_at_time(held: _HeldCue, elapsed_s: float) -> DisplayCue:
    cue = held.cue
    cue_age_s = cue.cue_age_s
    if cue.tracking_status != "tracked":
        cue_age_s += max(elapsed_s - held.refreshed_at_s, 0.0)
    return DisplayCue(
        participant_key=cue.participant_key,
        state=cue.state,
        action=cue.action,
        policy_status=cue.policy_status,
        page_index=cue.page_index,
        location_cxcywh=cue.location_cxcywh,
        visible_now=cue.visible_now,
        tracking_status=cue.tracking_status,
        cue_age_s=cue_age_s,
        confidence_pct=cue.confidence_pct,
    )


def _manifest_config(manifest: Mapping[str, object]) -> DeltaChannelConfig:
    return DeltaChannelConfig(
        heartbeat_interval_s=_required_positive_float(manifest, "heartbeat_interval_s"),
        cue_ttl_s=_required_positive_float(manifest, "cue_ttl_s"),
    )


def _display_confidence_percent(score: float) -> int:
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("decision score must be in [0, 1]")
    return int(math.floor(score * 100.0 + 0.5))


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
