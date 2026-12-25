"""Incremental State+Position encoding for live SignalRoom samples."""

from __future__ import annotations

from typing import Mapping

from tavc.compression.person_state import PersonStateV1, SignalRoomSampleV1, SignalRoomTraceV1
from tavc.compression.state_position import (
    StatePositionChannelConfig,
    _position_code_from_location,
    _upsert_event,
    _upsert_reason,
    state_position_channel_manifest,
)


class LiveStatePositionEncoder:
    """Produce the same event sequence as the batch codec, one sample at a time."""

    def __init__(
        self,
        *,
        session_id: str,
        model_version: str,
        expected_participants: int | None,
        nominal_sample_interval_s: float,
        config: StatePositionChannelConfig | None = None,
    ) -> None:
        self.config = config or StatePositionChannelConfig()
        self._context = SignalRoomTraceV1(
            session_id=session_id,
            model_version=model_version,
            expected_participants=expected_participants,
            nominal_sample_interval_s=nominal_sample_interval_s,
            samples=(),
        )
        self._previous: dict[str, PersonStateV1] = {}
        self._last_refresh_s: dict[str, float] = {}
        self._last_position: dict[str, object] = {}
        self._sequence = 0
        self._next_sample_index = 1
        self._last_elapsed_s = -1.0

    @property
    def manifest(self) -> dict[str, object]:
        return state_position_channel_manifest(self._context, self.config)

    @property
    def last_sequence(self) -> int:
        return self._sequence

    def encode_sample(self, sample: SignalRoomSampleV1) -> tuple[dict[str, object], ...]:
        """Encode one contiguous source sample without buffering future samples."""

        self._validate_sample(sample)
        current = {person.participant_key: person for person in sample.people}
        events: list[dict[str, object]] = []

        for participant_key in sorted(self._previous.keys() - current.keys()):
            prior = self._previous[participant_key]
            self._sequence += 1
            reason = "page_switch" if prior.page_index != sample.page_index else "absent"
            events.append(
                {
                    "record_type": "event",
                    "event_type": "clear",
                    "reason": reason,
                    "sequence": self._sequence,
                    "sample_index": sample.sample_index,
                    "session_elapsed_s": sample.session_elapsed_s,
                    "participant_key": participant_key,
                    "page_index": prior.page_index,
                }
            )
            self._last_refresh_s.pop(participant_key, None)
            self._last_position.pop(participant_key, None)

        for participant_key in sorted(current):
            person = current[participant_key]
            position_code = _position_code_from_location(person.location_cxcywh, self.config)
            prior = self._previous.get(participant_key)
            reason = _upsert_reason(
                prior,
                person,
                self._last_position.get(participant_key),
                position_code,
                self.config.position_mode,
                self.config.preserve_output_policy,
            )
            if reason is None:
                elapsed_since_refresh = sample.session_elapsed_s - self._last_refresh_s[participant_key]
                if elapsed_since_refresh >= self.config.heartbeat_interval_s:
                    reason = "heartbeat"
            if reason is None:
                continue
            self._sequence += 1
            events.append(
                _upsert_event(
                    person,
                    position_code=position_code,
                    config=self.config,
                    reason=reason,
                    sequence=self._sequence,
                )
            )
            self._last_refresh_s[participant_key] = sample.session_elapsed_s
            self._last_position[participant_key] = position_code

        self._previous = current
        self._next_sample_index += 1
        self._last_elapsed_s = sample.session_elapsed_s
        return tuple(events)

    def projected_cues(self, sample: SignalRoomSampleV1) -> dict[str, dict[str, object]]:
        """Project a source sample onto the fields retained by this channel."""

        output: dict[str, dict[str, object]] = {}
        for person in sample.people:
            position = _position_code_from_location(person.location_cxcywh, self.config)
            output[person.participant_key] = {
                "participant_key": person.participant_key,
                "state": person.state,
                "action": person.action,
                "policy_status": person.policy_status,
                "page_index": person.page_index,
                "position_code": _wire_position(position),
            }
        return output

    def _validate_sample(self, sample: SignalRoomSampleV1) -> None:
        if sample.session_id != self._context.session_id:
            raise ValueError("live sample session does not match encoder session")
        if sample.model_version != self._context.model_version:
            raise ValueError("live sample model version does not match encoder context")
        if sample.sample_index != self._next_sample_index:
            raise ValueError("live sample indices must be contiguous and start at 1")
        if sample.session_elapsed_s < self._last_elapsed_s:
            raise ValueError("live sample times must be non-decreasing")


def resolved_event_cue(event: Mapping[str, object]) -> dict[str, object]:
    """Resolve sparse action and policy overrides into a complete live cue."""

    from tavc.compression.state_location import STATE_ACTION_MAP

    state = str(event.get("state", ""))
    action = STATE_ACTION_MAP.get(state)
    if action is None:
        raise ValueError(f"unsupported live semantic state: {state!r}")
    position = event.get("position_code")
    return {
        "participant_key": str(event["participant_key"]),
        "state": state,
        "action": str(event.get("action_override", action)),
        "policy_status": str(event.get("policy_override", "show_feedback")),
        "page_index": int(event["page_index"]),
        "position_code": position,
    }


def _wire_position(value: object) -> object:
    return list(value) if isinstance(value, tuple) else value
