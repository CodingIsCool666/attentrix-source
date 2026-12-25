"""Reference wire channel and rate measurements for semantic feedback."""

from __future__ import annotations

import json
import math
from typing import Mapping

from tavc.compression.person_state import (
    CALIBRATOR_OUTPUT_ORDER,
    ENGAGEMENT_SCORE_ORDER,
    PERSON_STATE_SCHEMA_VERSION,
    SAMPLE_ENVELOPE_SCHEMA_VERSION,
    SignalRoomTraceV1,
)


FULL_WIRE_FORMAT_VERSION = "full_semantic_jsonl_v1"
PAYLOAD_RATE_SCOPE = "uncompressed_utf8_jsonl_payload_excluding_transport"


def full_channel_manifest(trace: SignalRoomTraceV1) -> dict[str, object]:
    """Return the one-time manifest shared by the Full wire stream."""

    return {
        "record_type": "manifest",
        "wire_format_version": FULL_WIRE_FORMAT_VERSION,
        "person_schema_version": PERSON_STATE_SCHEMA_VERSION,
        "sample_schema_version": SAMPLE_ENVELOPE_SCHEMA_VERSION,
        "session_id": trace.session_id,
        "model_version": trace.model_version,
        "expected_participants": trace.expected_participants,
        "nominal_sample_interval_s": trace.nominal_sample_interval_s,
        "engagement_score_order": list(ENGAGEMENT_SCORE_ORDER),
        "calibrator_output_order": list(CALIBRATOR_OUTPUT_ORDER),
        "timebase": "session_elapsed_seconds",
        "latency_scope": "backend_analysis_only",
        "payload_rate_scope": PAYLOAD_RATE_SCOPE,
    }


def encode_full_channel(trace: SignalRoomTraceV1) -> bytes:
    """Encode the manifest and every sample, including empty/clear samples."""

    records = [full_channel_manifest(trace), *(sample.to_wire_dict() for sample in trace.samples)]
    lines = [json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) for record in records]
    return ("\n".join(lines) + "\n").encode("utf-8")


def decode_full_channel(payload: bytes) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Decode and structurally validate the Full JSONL wire stream."""

    records: list[dict[str, object]] = []
    for line_number, line in enumerate(payload.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid Full payload JSON at line {line_number}: {exc.msg}") from exc
        if not isinstance(value, Mapping):
            raise ValueError(f"Full payload line {line_number} must be an object")
        records.append(dict(value))
    if not records or records[0].get("record_type") != "manifest":
        raise ValueError("Full payload must begin with a manifest")
    if records[0].get("wire_format_version") != FULL_WIRE_FORMAT_VERSION:
        raise ValueError("unsupported Full wire format")
    samples = records[1:]
    if any(record.get("record_type") != "sample" for record in samples):
        raise ValueError("all records after the manifest must be samples")
    return records[0], samples


def summarize_full_channel(trace: SignalRoomTraceV1, payload: bytes | None = None) -> dict[str, object]:
    """Return sample-weighted, reproducible Full-channel statistics."""

    encoded = encode_full_channel(trace) if payload is None else payload
    states = trace.person_states
    duration_s = trace.rate_duration_s
    payload_bits = len(encoded) * 8
    backend_times = [sample.backend_analysis_ms for sample in trace.samples]
    source_span_s = (
        trace.samples[-1].session_elapsed_s - trace.samples[0].session_elapsed_s
        if len(trace.samples) >= 2
        else 0.0
    )
    return {
        "channel": "full",
        "wire_format_version": FULL_WIRE_FORMAT_VERSION,
        "source_samples": len(trace.samples),
        "empty_samples": sum(not sample.people for sample in trace.samples),
        "person_observations": len(states),
        "unique_track_keys": len({state.participant_key for state in states}),
        "wire_records": len(trace.samples) + 1,
        "sample_messages": len(trace.samples),
        "source_span_s": round(source_span_s, 6),
        "rate_duration_s": None if duration_s is None else round(duration_s, 6),
        "rate_duration_convention": "max(last_session_elapsed_s, nominal_sample_interval_s)",
        "payload_bytes": len(encoded),
        "payload_bits": payload_bits,
        "payload_rate_scope": PAYLOAD_RATE_SCOPE,
        "serialized_payload_bits_per_second": (
            round(payload_bits / duration_s, 6) if duration_s is not None and duration_s > 0.0 else None
        ),
        "sample_messages_per_minute": (
            round(len(trace.samples) * 60.0 / duration_s, 6)
            if duration_s is not None and duration_s > 0.0
            else None
        ),
        "person_observations_per_minute": (
            round(len(states) * 60.0 / duration_s, 6)
            if duration_s is not None and duration_s > 0.0
            else None
        ),
        "backend_analysis_ms_p50": _percentile(backend_times, 0.50),
        "backend_analysis_ms_p95": _percentile(backend_times, 0.95),
        "latency_scope": "backend_analysis_only",
    }


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 6)
    weight = position - lower
    return round(ordered[lower] * (1.0 - weight) + ordered[upper] * weight, 6)
