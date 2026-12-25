"""Lightweight, session-local face tracking for the live audience dashboard.

The tracker intentionally uses only face geometry inside the current live
session.  It assigns stable visual labels such as ``Person 1`` and ``Person 2``
without claiming to identify anyone by name or persist biometric identities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot
from typing import Mapping, Sequence


NormalizedBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class FaceObservation:
    """One detected face and its model-ready feature row."""

    features: Mapping[str, float]
    bbox: NormalizedBox
    source: str = "unknown"
    context: Mapping[str, float] = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        left, top, right, bottom = self.bbox
        return ((left + right) / 2.0, (top + bottom) / 2.0)


@dataclass
class FaceTrack:
    """A locally tracked face across a short frame buffer."""

    local_id: int
    observations: list[FaceObservation | None]

    def latest_observation(self) -> FaceObservation | None:
        for observation in reversed(self.observations):
            if observation is not None:
                return observation
        return None


@dataclass
class AudienceMemberTrack:
    """One stable seat-level identity across overlapping video windows."""

    member_number: int
    bbox: NormalizedBox
    last_seen_window: int


class AudienceMemberTracker:
    """Assign stable, local Person N labels across analyzed video windows.

    The tracker uses only normalized face geometry. It is intended for a fixed
    classroom camera and does not perform biometric identification.
    """

    def __init__(self, max_gap_windows: int = 2, max_center_distance: float = 0.30) -> None:
        self.max_gap_windows = max(int(max_gap_windows), 0)
        self.max_center_distance = max(float(max_center_distance), 0.01)
        self._next_member_number = 1
        self._tracks: dict[int, AudienceMemberTrack] = {}

    def assign(self, rows: Sequence[Mapping[str, object]], window_index: int) -> list[dict[str, object]]:
        """Return rows enriched with stable session-local audience member ids."""

        active = {
            number: track
            for number, track in self._tracks.items()
            if int(window_index) - track.last_seen_window <= self.max_gap_windows + 1
        }
        unmatched_tracks = set(active)
        prepared = [(row, _row_bbox(row)) for row in rows]
        unmatched_rows = set(range(len(prepared)))
        candidates: list[tuple[float, int, int]] = []
        for member_number, track in active.items():
            track_center = _bbox_center(track.bbox)
            for row_index, (_, bbox) in enumerate(prepared):
                center = _bbox_center(bbox)
                center_distance = hypot(track_center[0] - center[0], track_center[1] - center[1])
                overlap = normalized_bbox_iou(track.bbox, bbox)
                if center_distance > self.max_center_distance and overlap < 0.04:
                    continue
                cost = center_distance + 0.25 * (1.0 - overlap)
                candidates.append((cost, member_number, row_index))

        assignments: dict[int, int] = {}
        for _, member_number, row_index in sorted(candidates):
            if member_number not in unmatched_tracks or row_index not in unmatched_rows:
                continue
            assignments[row_index] = member_number
            unmatched_tracks.remove(member_number)
            unmatched_rows.remove(row_index)

        for row_index in sorted(unmatched_rows, key=lambda index: _bbox_center(prepared[index][1])[0]):
            member_number = self._next_member_number
            self._next_member_number += 1
            assignments[row_index] = member_number

        output: list[dict[str, object]] = []
        for row_index, (row, bbox) in enumerate(prepared):
            member_number = assignments[row_index]
            self._tracks[member_number] = AudienceMemberTrack(
                member_number=member_number,
                bbox=bbox,
                last_seen_window=int(window_index),
            )
            output.append(
                {
                    **dict(row),
                    "audience_member_id": f"person_{member_number}",
                    "display_name": f"Person {member_number}",
                    "color_slot": ((member_number - 1) % 6) + 1,
                    "tracking_status": "tracked_across_windows",
                }
            )
        self._tracks = {
            number: track
            for number, track in self._tracks.items()
            if int(window_index) - track.last_seen_window <= self.max_gap_windows + 1
        }
        return sorted(output, key=lambda row: int(row.get("color_slot", 1)))


def _row_bbox(row: Mapping[str, object]) -> NormalizedBox:
    def value(key: str, default: float) -> float:
        try:
            return float(row.get(key, default))
        except (TypeError, ValueError):
            return default

    left = max(0.0, min(1.0, value("bbox_left", 0.0)))
    top = max(0.0, min(1.0, value("bbox_top", 0.0)))
    right = max(left, min(1.0, value("bbox_right", left)))
    bottom = max(top, min(1.0, value("bbox_bottom", top)))
    return (left, top, right, bottom)


def _bbox_center(bbox: NormalizedBox) -> tuple[float, float]:
    left, top, right, bottom = bbox
    return ((left + right) / 2.0, (top + bottom) / 2.0)


def normalized_bbox_iou(first: NormalizedBox, second: NormalizedBox) -> float:
    """Return intersection-over-union for two normalized face boxes."""

    first_left, first_top, first_right, first_bottom = first
    second_left, second_top, second_right, second_bottom = second
    left = max(first_left, second_left)
    top = max(first_top, second_top)
    right = min(first_right, second_right)
    bottom = min(first_bottom, second_bottom)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first_right - first_left) * max(0.0, first_bottom - first_top)
    second_area = max(0.0, second_right - second_left) * max(0.0, second_bottom - second_top)
    union = first_area + second_area - intersection
    return intersection / union if union > 1e-9 else 0.0


def track_face_observations(
    observation_frames: Sequence[Sequence[FaceObservation]],
    max_gap_frames: int = 1,
) -> list[FaceTrack]:
    """Associate face observations over a short sequence of frames.

    Classroom faces usually move modestly between adjacent live samples.  A
    conservative geometry match is therefore more reliable and faster here than
    treating every frame as a new identity.  New faces receive a new local track;
    stale tracks are not reused after a short absence.
    """

    tracks: list[FaceTrack] = []
    next_id = 1
    for frame_index, frame_observations in enumerate(observation_frames):
        for track in tracks:
            track.observations.append(None)

        unmatched_tracks = set(range(len(tracks)))
        unmatched_observations = set(range(len(frame_observations)))
        candidates: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(tracks):
            latest_index = next(
                (index for index in range(frame_index - 1, -1, -1) if track.observations[index] is not None),
                None,
            )
            if latest_index is None or frame_index - latest_index - 1 > max_gap_frames:
                continue
            previous = track.observations[latest_index]
            assert previous is not None
            previous_center = previous.center
            for observation_index, observation in enumerate(frame_observations):
                center_distance = hypot(previous_center[0] - observation.center[0], previous_center[1] - observation.center[1])
                overlap = normalized_bbox_iou(previous.bbox, observation.bbox)
                if center_distance > 0.24 and overlap < 0.04:
                    continue
                candidates.append((center_distance + 0.25 * (1.0 - overlap), track_index, observation_index))

        for _, track_index, observation_index in sorted(candidates):
            if track_index not in unmatched_tracks or observation_index not in unmatched_observations:
                continue
            tracks[track_index].observations[-1] = frame_observations[observation_index]
            unmatched_tracks.remove(track_index)
            unmatched_observations.remove(observation_index)

        for observation_index in sorted(unmatched_observations, key=lambda index: frame_observations[index].center[0]):
            tracks.append(
                FaceTrack(
                    local_id=next_id,
                    observations=[None] * frame_index + [frame_observations[observation_index]],
                )
            )
            next_id += 1

    return [track for track in tracks if track.latest_observation() is not None]
