"""Low-latency policy-aware semantic transport for SignalRoom Live v20."""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Callable, Mapping

from tavc.compression.baselines import full_channel_manifest
from tavc.compression.live_state_position import LiveStatePositionEncoder, resolved_event_cue
from tavc.compression.person_state import SignalRoomSampleV1, SignalRoomTraceV1
from tavc.compression.state_position import STATE_POSITION_WIRE_FORMAT_VERSION, StatePositionChannelConfig


LIVE_SEMANTIC_CONFIG = StatePositionChannelConfig(
    position_mode="quantized_center",
    quantized_center_bins=(16, 16),
    heartbeat_interval_s=5.0,
    cue_ttl_s=6.0,
    preserve_output_policy=True,
)
SEMANTIC_EVENTS_ARTIFACT = "semantic_events.jsonl"
SEMANTIC_SUMMARY_ARTIFACT = "semantic_transport_summary.json"
_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
_SSE_KIND = re.compile(r"^[a-z][a-z0-9_]{0,31}$")


@dataclass(frozen=True)
class _Lease:
    cue: dict[str, object]
    expires_at_monotonic: float


@dataclass
class _LiveSession:
    encoder: LiveStatePositionEncoder
    manifest: dict[str, object]
    event_path: Path
    summary_path: Path
    stream_id: int = 0
    history: deque[dict[str, object]] = field(default_factory=deque)
    active: dict[str, _Lease] = field(default_factory=dict)
    closed: bool = False
    source_samples: int = 0
    source_person_observations: int = 0
    full_payload_bytes: int = 0
    semantic_payload_bytes: int = 0
    semantic_sse_bytes: int = 0
    event_messages: int = 0
    explicit_clear_messages: int = 0
    sample_exact_matches: int = 0
    cue_matches: int = 0
    cue_comparisons: int = 0
    last_source_elapsed_s: float = 0.0
    client_latencies_ms: list[float] = field(default_factory=list)
    acknowledged_stream_ids: set[int] = field(default_factory=set)
    reconnect_count: int = 0
    truncated_reconnect_count: int = 0
    delivered_sse_messages: int = 0
    delivered_sse_bytes: int = 0
    keepalive_messages: int = 0
    keepalive_bytes: int = 0
    publish_errors: list[str] = field(default_factory=list)


class LiveSemanticTransport:
    """Publish incremental semantic events and retain bounded reconnect history."""

    def __init__(
        self,
        root: str | Path,
        *,
        config: StatePositionChannelConfig | None = None,
        history_limit: int = 4096,
        monotonic: Callable[[], float] = time.monotonic,
        epoch_ms: Callable[[], float] | None = None,
    ) -> None:
        if history_limit < 16:
            raise ValueError("history_limit must be at least 16")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = config or LIVE_SEMANTIC_CONFIG
        self.history_limit = int(history_limit)
        self._monotonic = monotonic
        self._epoch_ms = epoch_ms or (lambda: time.time() * 1000.0)
        self._sessions: dict[str, _LiveSession] = {}
        self._lock = threading.RLock()

    def public_config(self) -> dict[str, object]:
        return {
            "status": "ready",
            "wire_format_version": STATE_POSITION_WIRE_FORMAT_VERSION,
            "position_mode": self.config.position_mode,
            "quantized_center_bins": list(self.config.quantized_center_bins),
            "heartbeat_interval_s": self.config.heartbeat_interval_s,
            "cue_ttl_s": self.config.cue_ttl_s,
            "preserve_output_policy": self.config.preserve_output_policy,
            "transport": "server_sent_events",
        }

    def register_session(
        self,
        session_id: str,
        *,
        model_version: str,
        expected_participants: int | None,
        nominal_sample_interval_s: float,
    ) -> dict[str, object]:
        with self._lock:
            if session_id in self._sessions:
                return self.public_config()
            session_dir = self._session_dir(session_id)
            session_dir.mkdir(parents=True, exist_ok=True)
            encoder = LiveStatePositionEncoder(
                session_id=session_id,
                model_version=model_version,
                expected_participants=expected_participants,
                nominal_sample_interval_s=nominal_sample_interval_s,
                config=self.config,
            )
            state = _LiveSession(
                encoder=encoder,
                manifest=encoder.manifest,
                event_path=session_dir / SEMANTIC_EVENTS_ARTIFACT,
                summary_path=session_dir / SEMANTIC_SUMMARY_ARTIFACT,
                history=deque(maxlen=self.history_limit),
            )
            state.event_path.unlink(missing_ok=True)
            self._sessions[session_id] = state
            full_trace = SignalRoomTraceV1(
                session_id=session_id,
                model_version=model_version,
                expected_participants=expected_participants,
                nominal_sample_interval_s=nominal_sample_interval_s,
                samples=(),
            )
            state.full_payload_bytes = _jsonl_size(full_channel_manifest(full_trace))
            envelope = self._publish_envelope(state, "manifest", state.manifest)
            state.semantic_payload_bytes = _jsonl_size(state.manifest)
            state.semantic_sse_bytes = len(format_sse_message(envelope).encode("utf-8"))
            self._write_summary(state)
            return self.public_config()

    def publish_sample(self, sample: SignalRoomSampleV1) -> tuple[dict[str, object], ...]:
        with self._lock:
            state = self._state(sample.session_id)
            if state.closed:
                raise ValueError("semantic transport session is already closed")
            events = state.encoder.encode_sample(sample)
            envelopes: list[dict[str, object]] = []
            now = self._monotonic()
            for event in events:
                kind = str(event["event_type"])
                envelope = self._publish_envelope(state, kind, event)
                envelopes.append(envelope)
                state.event_messages += 1
                state.semantic_payload_bytes += _jsonl_size(event)
                state.semantic_sse_bytes += len(format_sse_message(envelope).encode("utf-8"))
                participant_key = str(event["participant_key"])
                if kind == "clear":
                    state.active.pop(participant_key, None)
                    state.explicit_clear_messages += 1
                else:
                    state.active[participant_key] = _Lease(
                        cue=resolved_event_cue(event),
                        expires_at_monotonic=now + self.config.cue_ttl_s,
                    )

            state.source_samples += 1
            state.source_person_observations += len(sample.people)
            state.last_source_elapsed_s = sample.session_elapsed_s
            state.full_payload_bytes += _jsonl_size(sample.to_wire_dict())
            expected = state.encoder.projected_cues(sample)
            actual = {key: dict(lease.cue) for key, lease in state.active.items()}
            state.sample_exact_matches += int(actual == expected)
            for participant_key, expected_cue in expected.items():
                state.cue_comparisons += 1
                state.cue_matches += int(actual.get(participant_key) == expected_cue)
            self._write_summary(state)
            return tuple(envelopes)

    def snapshot(self, session_id: str) -> dict[str, object]:
        with self._lock:
            state = self._state(session_id)
            now = self._monotonic()
            self._prune_expired(state, now)
            cues = []
            for participant_key in sorted(state.active):
                lease = state.active[participant_key]
                remaining_ms = max(int(round((lease.expires_at_monotonic - now) * 1000.0)), 0)
                cues.append({**lease.cue, "lease_remaining_ms": remaining_ms})
            return {
                "wire_format_version": STATE_POSITION_WIRE_FORMAT_VERSION,
                "stream_id": state.stream_id,
                "closed": state.closed,
                "config": self.public_config(),
                "cues": cues,
            }

    def bootstrap(
        self,
        session_id: str,
        *,
        after_stream_id: int | None = None,
    ) -> list[dict[str, object]]:
        with self._lock:
            state = self._state(session_id)
            if after_stream_id is not None:
                state.reconnect_count += 1
                history = list(state.history)
                first_id = int(history[0]["stream_id"]) if history else state.stream_id + 1
                if first_id - 1 <= after_stream_id <= state.stream_id:
                    return [item for item in history if int(item["stream_id"]) > after_stream_id]
                state.truncated_reconnect_count += 1
            snapshot_record = self.snapshot(session_id)
            bootstrap = [
                self._bootstrap_envelope(state, "manifest", state.manifest),
                self._bootstrap_envelope(state, "snapshot", snapshot_record),
            ]
            if state.closed:
                bootstrap.append(
                    self._bootstrap_envelope(
                        state,
                        "close",
                        {"reason": "session_finished", "clear_all": True},
                    )
                )
            return bootstrap

    def events_after(self, session_id: str, after_stream_id: int) -> list[dict[str, object]]:
        with self._lock:
            state = self._state(session_id)
            history = list(state.history)
            first_id = int(history[0]["stream_id"]) if history else state.stream_id + 1
            if after_stream_id < first_id - 1:
                state.truncated_reconnect_count += 1
                return [
                    self._bootstrap_envelope(state, "manifest", state.manifest),
                    self._bootstrap_envelope(state, "snapshot", self.snapshot(session_id)),
                ]
            return [item for item in history if int(item["stream_id"]) > after_stream_id]

    def is_closed(self, session_id: str) -> bool:
        with self._lock:
            return self._state(session_id).closed

    def record_ack(self, session_id: str, stream_id: int, *, latency_ms: float) -> None:
        latency = float(latency_ms)
        if not math.isfinite(latency) or not 0.0 <= latency <= 60_000.0:
            raise ValueError("client latency must be a finite value between 0 and 60000 ms")
        with self._lock:
            state = self._state(session_id)
            sequence = int(stream_id)
            if sequence < 0 or sequence > state.stream_id:
                raise ValueError("acknowledged stream id is outside the published range")
            if sequence in state.acknowledged_stream_ids:
                return
            state.acknowledged_stream_ids.add(sequence)
            state.client_latencies_ms.append(latency)
            self._write_summary(state)

    def record_delivery(
        self,
        session_id: str,
        envelopes: list[Mapping[str, object]] | tuple[Mapping[str, object], ...],
        *,
        byte_count: int,
    ) -> None:
        """Count bytes actually yielded to one SSE client, including reconnects."""

        size = int(byte_count)
        if size < 0:
            raise ValueError("delivered byte_count must be non-negative")
        with self._lock:
            state = self._state(session_id)
            state.delivered_sse_messages += len(envelopes)
            state.delivered_sse_bytes += size
            self._write_summary(state)

    def record_keepalive(self, session_id: str, *, byte_count: int) -> None:
        size = int(byte_count)
        if size < 0:
            raise ValueError("keepalive byte_count must be non-negative")
        with self._lock:
            state = self._state(session_id)
            state.keepalive_messages += 1
            state.keepalive_bytes += size

    def record_publish_error(self, session_id: str, error: object) -> None:
        with self._lock:
            state = self._state(session_id)
            message = str(error).strip() or type(error).__name__
            state.publish_errors.append(message[:500])
            self._write_summary(state)

    def finish_session(self, session_id: str) -> dict[str, object]:
        with self._lock:
            state = self._state(session_id)
            if not state.closed:
                state.active.clear()
                envelope = self._publish_envelope(
                    state,
                    "close",
                    {"reason": "session_finished", "clear_all": True},
                )
                state.semantic_payload_bytes += _jsonl_size(envelope["record"])
                state.semantic_sse_bytes += len(format_sse_message(envelope).encode("utf-8"))
                state.closed = True
            return self._write_summary(state)

    def summary(self, session_id: str) -> dict[str, object]:
        with self._lock:
            return self._summary(self._state(session_id))

    def _publish_envelope(
        self,
        state: _LiveSession,
        kind: str,
        record: Mapping[str, object],
    ) -> dict[str, object]:
        state.stream_id += 1
        envelope = {
            "stream_id": state.stream_id,
            "kind": kind,
            "published_at_epoch_ms": round(float(self._epoch_ms()), 3),
            "record": dict(record),
        }
        state.history.append(envelope)
        with state.event_path.open("a", encoding="utf-8") as handle:
            handle.write(_json_line(envelope))
        return envelope

    def _bootstrap_envelope(
        self,
        state: _LiveSession,
        kind: str,
        record: Mapping[str, object],
    ) -> dict[str, object]:
        return {
            "stream_id": state.stream_id,
            "kind": kind,
            "published_at_epoch_ms": round(float(self._epoch_ms()), 3),
            "record": dict(record),
        }

    def _summary(self, state: _LiveSession) -> dict[str, object]:
        duration_s = max(
            state.last_source_elapsed_s,
            float(state.manifest["nominal_sample_interval_s"]),
        ) if state.source_samples else None
        reduction = (
            1.0 - state.semantic_payload_bytes / state.full_payload_bytes
            if state.full_payload_bytes
            else None
        )
        return {
            "wire_format_version": STATE_POSITION_WIRE_FORMAT_VERSION,
            "transport": "server_sent_events",
            "closed": state.closed,
            "position_mode": self.config.position_mode,
            "quantized_center_bins": list(self.config.quantized_center_bins),
            "heartbeat_interval_s": self.config.heartbeat_interval_s,
            "cue_ttl_s": self.config.cue_ttl_s,
            "preserve_output_policy": self.config.preserve_output_policy,
            "source_samples": state.source_samples,
            "source_person_observations": state.source_person_observations,
            "event_messages": state.event_messages,
            "explicit_clear_messages": state.explicit_clear_messages,
            "full_payload_bytes": state.full_payload_bytes,
            "semantic_payload_bytes": state.semantic_payload_bytes,
            "semantic_sse_bytes": state.semantic_sse_bytes,
            "delivered_sse_messages": state.delivered_sse_messages,
            "delivered_sse_bytes": state.delivered_sse_bytes,
            "keepalive_messages": state.keepalive_messages,
            "keepalive_bytes": state.keepalive_bytes,
            "payload_reduction_fraction_vs_full": (
                None if reduction is None else round(reduction, 6)
            ),
            "rate_duration_s": None if duration_s is None else round(duration_s, 6),
            "semantic_payload_bits_per_second": (
                None
                if duration_s is None
                else round(state.semantic_payload_bytes * 8.0 / duration_s, 6)
            ),
            "sample_exact_semantic_agreement": _ratio(
                state.sample_exact_matches,
                state.source_samples,
            ),
            "state_action_policy_agreement": _ratio(
                state.cue_matches,
                state.cue_comparisons,
            ),
            "client_ack_count": len(state.client_latencies_ms),
            "client_latency_ms_p50": _percentile(state.client_latencies_ms, 0.50),
            "client_latency_ms_p95": _percentile(state.client_latencies_ms, 0.95),
            "reconnect_count": state.reconnect_count,
            "truncated_reconnect_count": state.truncated_reconnect_count,
            "publish_error_count": len(state.publish_errors),
            "last_publish_error": state.publish_errors[-1] if state.publish_errors else None,
        }

    def _write_summary(self, state: _LiveSession) -> dict[str, object]:
        summary = self._summary(state)
        temporary = state.summary_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        temporary.replace(state.summary_path)
        return summary

    def _prune_expired(self, state: _LiveSession, now: float) -> None:
        expired = [key for key, lease in state.active.items() if lease.expires_at_monotonic <= now]
        for key in expired:
            state.active.pop(key, None)

    def _state(self, session_id: str) -> _LiveSession:
        try:
            return self._sessions[session_id]
        except KeyError as exc:
            raise KeyError("unknown semantic transport session") from exc

    def _session_dir(self, session_id: str) -> Path:
        if not _SESSION_ID.fullmatch(str(session_id)):
            raise ValueError("invalid semantic transport session id")
        root = self.root.resolve()
        target = (root / str(session_id)).resolve()
        if target.parent != root:
            raise ValueError("invalid semantic transport session path")
        return target


def format_sse_message(envelope: Mapping[str, object]) -> str:
    """Serialize one validated transport envelope as a single SSE event."""

    stream_id = int(envelope.get("stream_id", -1))
    if stream_id < 0:
        raise ValueError("SSE stream_id must be non-negative")
    kind = str(envelope.get("kind", ""))
    if not _SSE_KIND.fullmatch(kind):
        raise ValueError("SSE kind must contain only lowercase letters, digits, and underscores")
    payload = json.dumps(dict(envelope), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return f"id: {stream_id}\nevent: {kind}\ndata: {payload}\n\n"


def _json_line(value: Mapping[str, object]) -> str:
    return json.dumps(dict(value), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def _jsonl_size(value: Mapping[str, object]) -> int:
    return len(_json_line(value).encode("utf-8"))


def _ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator <= 0 else round(numerator / denominator, 6)


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return round(ordered[0], 6)
    position = (len(ordered) - 1) * quantile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return round(ordered[lower], 6)
    weight = position - lower
    return round(ordered[lower] * (1.0 - weight) + ordered[upper] * weight, 6)
