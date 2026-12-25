"""Session storage and labeling metrics for the classroom feedback app."""

from __future__ import annotations

import csv
import json
import math
import re
import secrets
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Mapping, Sequence

from tavc.app.guided_modes import recording_mode_record
from tavc.app.participants import ParticipantRegistry, extract_participant_signature
from tavc.prototype.audience_video import (
    AudienceVideoFeatureExtractor,
    RuntimeSafetyConfig,
    aggregate_individual_room_feedback,
    aggregate_room_timeline,
    analyze_frames,
    analyze_video,
    apply_sustained_low_override,
    runtime_behavior_config,
    summarize_timeline,
    sustained_low_evidence,
    write_contact_sheet,
    write_csv,
    write_json,
    write_presenter_html,
)
from tavc.prototype.natural_concern_guard import (
    NaturalConcernGuardPolicy,
    apply_natural_concern_guard_rows,
    head_away_candidate_evidence,
    load_natural_concern_guard,
)
from tavc.signalroom.runtime_assets import BUNDLED_CALIBRATOR_PATH


LABELS_3CLASS = ["low_re_engage", "confused", "engaged", "highly_engaged"]
LABELS_WITH_UNCLEAR = [*LABELS_3CLASS, "unclear"]
SESSION_PURPOSES = {"demo", "evaluation"}
DEFAULT_SESSION_ROOT = Path("results/classroom_app_sessions")


@dataclass(frozen=True)
class AppAnalysisConfig:
    """Runtime analysis settings used by the app."""

    window_seconds: float = 10.0
    stride_seconds: float = 5.0
    frames_per_window: int = 32
    image_size: int = 512
    max_faces: int = 8
    preserve_aspect: bool = False
    mirror_ensemble: bool = False
    mirror_hand_ensemble: bool | None = None
    scoring_mode: str = "heuristic"
    calibrator_path: str = str(BUNDLED_CALIBRATOR_PATH)
    natural_guard_path: str = "configs/classroom_engaged_first_policy_v6_head_pose_corroboration.json"
    min_detection_rate: float = 0.35
    min_average_faces: float = 0.35
    min_current_faces: float = 0.0
    min_brightness: float = 0.04
    min_sharpness: float = 0.002
    live_frames_per_window: int = 4
    live_min_detection_rate: float = 0.25
    live_min_average_faces: float = 0.25
    live_min_current_faces: float = 1.0
    behavior_policy: str = "balanced"

    @classmethod
    def from_mapping(cls, data: Mapping[str, object] | None) -> "AppAnalysisConfig":
        if not data:
            return cls()
        values = {}
        for field in cls.__dataclass_fields__:  # type: ignore[attr-defined]
            if field in data and data[field] not in (None, ""):
                default = getattr(cls, field)
                if field == "mirror_hand_ensemble":
                    values[field] = str(data[field]).strip().lower() in {"1", "true", "yes", "on"}
                elif isinstance(default, bool):
                    values[field] = str(data[field]).strip().lower() in {"1", "true", "yes", "on"}
                elif isinstance(default, int):
                    values[field] = int(data[field])
                elif isinstance(default, float):
                    values[field] = float(data[field])
                else:
                    values[field] = str(data[field])
        return cls(**values)


class ClassroomSessionManager:
    """Manage local app sessions and artifacts."""

    def __init__(self, root: str | Path = DEFAULT_SESSION_ROOT) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._live_buffers: dict[str, list[object]] = {}
        self._live_low_evidence_streaks: dict[str, int] = {}
        self._live_person_low_evidence_streaks: dict[str, dict[str, int]] = {}
        self._live_person_head_away_streaks: dict[str, dict[str, int]] = {}
        self._live_person_tracks: dict[str, dict[str, object]] = {}
        self._live_extractors: dict[str, AudienceVideoFeatureExtractor] = {}
        self._natural_guard_cache: dict[str, tuple[int, NaturalConcernGuardPolicy]] = {}
        self.participants = ParticipantRegistry(self.root / "_participants" / "participant_registry.json")

    def create_session(
        self,
        manual_participant_id: str | None = None,
        recording_mode: str | None = None,
        session_purpose: str | None = None,
    ) -> dict[str, object]:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        session_id = f"{timestamp}_{secrets.token_hex(3)}"
        session_dir = self.session_dir(session_id, must_exist=False)
        session_dir.mkdir(parents=True, exist_ok=False)
        participant = manual_participant_record(manual_participant_id) if manual_participant_id else None
        guided_mode = recording_mode_record(recording_mode)
        purpose = normalize_session_purpose(session_purpose)
        state = {
            "session_id": session_id,
            "created_at": timestamp,
            "status": "created",
            "session_purpose": purpose,
            "session_dir": str(session_dir),
            "recording": None,
            "analysis": None,
            "labels": None,
            "metrics": None,
            "participant": participant,
            "recording_mode": guided_mode,
        }
        if participant:
            (session_dir / "participant.json").write_text(json.dumps(participant, indent=2), encoding="utf-8")
        self._write_state(session_id, state)
        self._live_person_tracks.pop(session_id, None)
        self._live_person_low_evidence_streaks.pop(session_id, None)
        self._live_person_head_away_streaks.pop(session_id, None)
        self._live_extractors.pop(session_id, None)
        return state

    def session_dir(self, session_id: str, must_exist: bool = True) -> Path:
        if not _valid_session_id(session_id):
            raise ValueError(f"Invalid session id: {session_id!r}")
        path = (self.root / session_id).resolve()
        root = self.root.resolve()
        if not str(path).lower().startswith(str(root).lower()):
            raise ValueError(f"Session path escapes root: {session_id!r}")
        if must_exist and not path.exists():
            raise FileNotFoundError(f"Unknown session id: {session_id}")
        return path

    def read_state(self, session_id: str) -> dict[str, object]:
        path = self.session_dir(session_id) / "session.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def save_recording(self, session_id: str, filename: str, data: bytes) -> dict[str, object]:
        session_dir = self.session_dir(session_id)
        suffix = Path(filename).suffix.lower() or ".webm"
        if suffix not in {".webm", ".mp4", ".avi", ".mov", ".mkv"}:
            suffix = ".webm"
        recording_path = session_dir / f"recording{suffix}"
        recording_path.write_bytes(data)
        converted_path = None
        if suffix != ".mp4":
            converted_path = self._try_convert_to_mp4(recording_path)
        state = self.read_state(session_id)
        state["status"] = "recorded"
        state["recording"] = {
            "original_path": str(recording_path),
            "analysis_path": str(converted_path or recording_path),
            "converted_path": str(converted_path) if converted_path else "",
            "bytes": recording_path.stat().st_size,
        }
        participant = state.get("participant")
        if isinstance(participant, Mapping) and participant.get("match_status") == "manual":
            state["participant"] = dict(participant)
        else:
            state["participant"] = self.assign_participant(session_id, converted_path or recording_path)
        self._write_state(session_id, state)
        return state

    def assign_participant(self, session_id: str, video_path: str | Path) -> dict[str, object]:
        """Assign an automatic local participant id from a saved recording."""
        session_dir = self.session_dir(session_id)
        try:
            result = extract_participant_signature(video_path)
            participant = self.participants.assign(result.signature, session_id, result.metadata)
            participant["participant_source"] = "auto_face"
        except Exception as exc:  # Keep recording flow alive if identity grouping fails.
            participant = {
                "auto_participant_id": "unknown",
                "participant_source": "auto_face",
                "match_status": "failed",
                "match_similarity": 0.0,
                "match_threshold": self.participants.match_threshold,
                "method": "largest_face_signature_v1",
                "face_signature_status": "failed",
                "face_signature_reason": str(exc),
            }
        (session_dir / "participant.json").write_text(json.dumps(participant, indent=2), encoding="utf-8")
        return participant

    def analyze_recording(self, session_id: str, config: AppAnalysisConfig | Mapping[str, object] | None = None) -> dict[str, object]:
        state = self.read_state(session_id)
        recording = state.get("recording")
        if not isinstance(recording, Mapping) or not recording.get("analysis_path"):
            raise FileNotFoundError("No recording has been uploaded for this session.")
        analysis_config = config if isinstance(config, AppAnalysisConfig) else AppAnalysisConfig.from_mapping(config)
        safety = RuntimeSafetyConfig(
            min_detection_rate=analysis_config.min_detection_rate,
            min_average_faces=analysis_config.min_average_faces,
            min_current_faces=analysis_config.min_current_faces,
            min_brightness=analysis_config.min_brightness,
            min_sharpness=analysis_config.min_sharpness,
        )
        session_dir = self.session_dir(session_id)
        result = analyze_video(
            video_path=str(recording["analysis_path"]),
            window_seconds=analysis_config.window_seconds,
            stride_seconds=analysis_config.stride_seconds,
            frames_per_window=analysis_config.frames_per_window,
            image_size=analysis_config.image_size,
            max_faces=analysis_config.max_faces,
            scoring_mode=analysis_config.scoring_mode,
            calibrator_path=analysis_config.calibrator_path,
            safety=safety,
            behavior_policy=analysis_config.behavior_policy,
        )
        windows = result["windows"]
        raw_individual_windows = result.get("individual_windows", [])
        raw_room_aggregate_windows = result.get("room_aggregate_windows") or aggregate_room_timeline(  # type: ignore[arg-type]
            windows,
            raw_individual_windows,
        )
        natural_guard = self._natural_guard_for(analysis_config.natural_guard_path)
        individual_windows = apply_natural_concern_guard_rows(  # type: ignore[arg-type]
            raw_individual_windows,
            natural_guard,
        )
        room_aggregate_windows = aggregate_room_timeline(windows, individual_windows)  # type: ignore[arg-type]
        result["individual_windows"] = individual_windows
        result["room_aggregate_windows"] = room_aggregate_windows
        result["natural_guard"] = natural_guard.to_dict()
        result["pre_guard_room_summary"] = summarize_timeline(raw_room_aggregate_windows)  # type: ignore[arg-type]
        result["pooled_summary"] = result.get("pooled_summary") or summarize_timeline(windows)  # type: ignore[arg-type]
        result["summary"] = summarize_timeline(room_aggregate_windows)  # type: ignore[arg-type]
        write_csv(session_dir / "model_windows.csv", windows)  # type: ignore[arg-type]
        write_csv(session_dir / "individual_model_windows.csv", raw_individual_windows)  # type: ignore[arg-type]
        write_csv(session_dir / "individual_model_windows_natural_guard.csv", individual_windows)
        write_csv(session_dir / "room_aggregate_windows.csv", raw_room_aggregate_windows)  # type: ignore[arg-type]
        write_csv(session_dir / "room_aggregate_windows_natural_guard.csv", room_aggregate_windows)
        write_json(session_dir / "summary.json", result)
        write_presenter_html(session_dir / "presenter_display.html", result)
        write_contact_sheet(session_dir / "contact_sheet.jpg", result.get("_contact_frames", []))  # type: ignore[arg-type]
        _write_person_thumbnails(session_dir, result.get("_individual_thumbnails", []))  # type: ignore[arg-type]
        person_ids = {
            str(row.get("audience_member_id", ""))
            for row in raw_individual_windows
            if isinstance(row, Mapping) and row.get("audience_member_id")
        }
        state["status"] = "analyzed"
        state["analysis"] = {
            "config": analysis_config.__dict__,
            "window_count": len(windows),  # type: ignore[arg-type]
            "individual_window_count": len(individual_windows),  # type: ignore[arg-type]
            "room_aggregate_window_count": len(room_aggregate_windows),  # type: ignore[arg-type]
            "tracked_people_count": len(person_ids),
            "summary": result["summary"],
            "pre_guard_room_summary": result["pre_guard_room_summary"],
            "pooled_summary": result.get("pooled_summary", {}),
            "natural_guard": natural_guard.to_dict(),
            "artifacts": _artifact_paths(session_dir),
        }
        self._write_state(session_id, state)
        return state

    def analyze_live_frame(self, session_id: str, image_bytes: bytes, config: AppAnalysisConfig | Mapping[str, object] | None = None) -> dict[str, object]:
        from PIL import Image

        self.session_dir(session_id)
        analysis_config = config if isinstance(config, AppAnalysisConfig) else AppAnalysisConfig.from_mapping(config)
        frame = Image.open(BytesIO(image_bytes)).convert("RGB")
        buffer = self._live_buffers.setdefault(session_id, [])
        buffer.append(frame)
        max_frames = max(int(analysis_config.live_frames_per_window), 1)
        if len(buffer) > max_frames:
            del buffer[:-max_frames]
        safety = RuntimeSafetyConfig(
            min_detection_rate=analysis_config.live_min_detection_rate,
            min_average_faces=analysis_config.live_min_average_faces,
            min_current_faces=analysis_config.live_min_current_faces,
            min_brightness=analysis_config.min_brightness,
            min_sharpness=analysis_config.min_sharpness,
        )
        extractor = self._live_extractor_for(session_id, analysis_config)
        result = analyze_frames(
            frames=buffer,
            frames_per_window=min(max(len(buffer), 1), max_frames),
            image_size=analysis_config.image_size,
            max_faces=analysis_config.max_faces,
            calibrator_path=analysis_config.calibrator_path,
            safety=safety,
            behavior_policy=analysis_config.behavior_policy,
            extractor=extractor,
        )
        latest = result["windows"][0]
        behavior_config = runtime_behavior_config(analysis_config.behavior_policy)
        if sustained_low_evidence(latest, behavior_config):
            self._live_low_evidence_streaks[session_id] = self._live_low_evidence_streaks.get(session_id, 0) + 1
        else:
            self._live_low_evidence_streaks[session_id] = 0
        latest["low_evidence_streak"] = self._live_low_evidence_streaks[session_id]
        latest["behavior_policy"] = behavior_config.mode
        if (
            self._live_low_evidence_streaks[session_id] >= behavior_config.live_min_consecutive
            and latest.get("feedback_3class") in {"engaged", "highly_engaged"}
        ):
            latest = apply_sustained_low_override(latest, behavior_config)
            latest["low_evidence_streak"] = self._live_low_evidence_streaks[session_id]
        raw_individuals = result.get("individuals", [])
        visible_individuals = [
            dict(item)
            for item in raw_individuals
            if isinstance(item, Mapping) and bool(item.get("visible_now", False))
        ]
        individuals = self._assign_live_person_ids(session_id, visible_individuals)
        individuals = self._apply_live_person_behavior_streaks(session_id, individuals, behavior_config)
        natural_guard = self._natural_guard_for(analysis_config.natural_guard_path)
        individuals = self._apply_live_person_head_away_streaks(
            session_id,
            individuals,
            natural_guard,
        )
        individuals = apply_natural_concern_guard_rows(individuals, natural_guard)
        latest["individuals"] = individuals
        latest["audience_summary"] = summarize_live_audience(individuals)
        latest["natural_guard"] = natural_guard.to_dict()
        latest["frames_buffered"] = len(buffer)
        return latest

    def prepare_live_analyzer(
        self,
        session_id: str,
        config: AppAnalysisConfig | Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """Warm the local face detector while the camera preview is being opened."""

        self.session_dir(session_id)
        analysis_config = config if isinstance(config, AppAnalysisConfig) else AppAnalysisConfig.from_mapping(config)
        extractor = self._live_extractor_for(session_id, analysis_config)
        ready = extractor.warm_up()
        return {
            "ready": bool(ready),
            "backend": extractor.backend,
            "message": "Live audience detector ready." if ready else "Using the lightweight face-detection fallback.",
        }

    def release_live_analyzer(self, session_id: str) -> None:
        """Release transient inference state after a live product session."""

        self._live_buffers.pop(session_id, None)
        self._live_low_evidence_streaks.pop(session_id, None)
        self._live_person_low_evidence_streaks.pop(session_id, None)
        self._live_person_head_away_streaks.pop(session_id, None)
        self._live_person_tracks.pop(session_id, None)
        extractor = self._live_extractors.pop(session_id, None)
        if extractor is not None:
            extractor.close()

    def _live_extractor_for(self, session_id: str, config: AppAnalysisConfig) -> AudienceVideoFeatureExtractor:
        extractor = self._live_extractors.get(session_id)
        mirror_hand_ensemble = (
            config.mirror_ensemble
            if config.mirror_hand_ensemble is None
            else config.mirror_hand_ensemble
        )
        if (
            extractor is None
            or extractor.max_faces != config.max_faces
            or extractor.image_size != config.image_size
            or extractor.preserve_aspect != config.preserve_aspect
            or extractor.mirror_ensemble != config.mirror_ensemble
            or extractor.mirror_hand_ensemble != mirror_hand_ensemble
        ):
            if extractor is not None:
                extractor.close()
            extractor = AudienceVideoFeatureExtractor(
                max_faces=config.max_faces,
                image_size=config.image_size,
                preserve_aspect=config.preserve_aspect,
                mirror_ensemble=config.mirror_ensemble,
                mirror_hand_ensemble=config.mirror_hand_ensemble,
            )
            self._live_extractors[session_id] = extractor
        return extractor

    def _natural_guard_for(self, path: str | Path | None) -> NaturalConcernGuardPolicy:
        """Load a versioned policy and refresh it when the JSON changes."""

        if path is None:
            return NaturalConcernGuardPolicy(enabled=False)
        policy_path = Path(path)
        cache_key = str(policy_path.resolve())
        modified = policy_path.stat().st_mtime_ns if policy_path.exists() else -1
        cached = self._natural_guard_cache.get(cache_key)
        if cached is None or cached[0] != modified:
            cached = (modified, load_natural_concern_guard(policy_path))
            self._natural_guard_cache[cache_key] = cached
        return cached[1]

    def _assign_live_person_ids(self, session_id: str, individuals: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
        """Attach stable, session-local Person N labels using face position.

        The labels are intentionally visual identifiers for the live dashboard,
        not a biometric identity system.  They last only for the active session.
        """

        state = self._live_person_tracks.setdefault(session_id, {"tick": 0, "next_index": 1, "people": {}})
        tick = int(state.get("tick", 0)) + 1
        state["tick"] = tick
        stored_people = state.get("people")
        if not isinstance(stored_people, dict):
            stored_people = {}
            state["people"] = stored_people
        available = {
            str(person_id): dict(record)
            for person_id, record in stored_people.items()
            if isinstance(record, Mapping) and tick - int(record.get("last_seen_tick", 0)) <= 6
        }
        unmatched_ids = set(available)
        assigned: list[dict[str, object]] = []
        for row in sorted(individuals, key=lambda item: _live_person_center(item)[0]):
            center_x, center_y = _live_person_center(row)
            best_id = ""
            best_distance = float("inf")
            for person_id in unmatched_ids:
                record = available[person_id]
                distance = math.hypot(center_x - float(record.get("center_x", center_x)), center_y - float(record.get("center_y", center_y)))
                if distance < best_distance:
                    best_distance = distance
                    best_id = person_id
            if best_id and best_distance <= 0.28:
                person_id = best_id
                record = available[person_id]
                unmatched_ids.remove(person_id)
            else:
                number = int(state.get("next_index", 1))
                state["next_index"] = number + 1
                person_id = f"person_{number}"
                record = {
                    "display_name": f"Person {number}",
                    "color_slot": ((number - 1) % 6) + 1,
                }
            enriched = {
                **dict(row),
                "audience_member_id": person_id,
                "display_name": str(record.get("display_name", person_id.replace("_", " ").title())),
                "color_slot": int(record.get("color_slot", 1)),
                "tracking_status": "tracked",
            }
            stored_people[person_id] = {
                "display_name": enriched["display_name"],
                "color_slot": enriched["color_slot"],
                "center_x": center_x,
                "center_y": center_y,
                "last_seen_tick": tick,
            }
            assigned.append(enriched)
        state["people"] = {
            person_id: record
            for person_id, record in stored_people.items()
            if isinstance(record, Mapping) and tick - int(record.get("last_seen_tick", 0)) <= 12
        }
        return sorted(assigned, key=lambda item: int(item.get("color_slot", 1)))

    def _apply_live_person_behavior_streaks(
        self,
        session_id: str,
        individuals: Sequence[Mapping[str, object]],
        behavior_config,
    ) -> list[dict[str, object]]:
        """Confirm low-engagement alerts per person instead of across the group."""

        streaks = self._live_person_low_evidence_streaks.setdefault(session_id, {})
        output: list[dict[str, object]] = []
        current_ids = set()
        for row in individuals:
            person = dict(row)
            person_id = str(person.get("audience_member_id", ""))
            if not person_id:
                continue
            current_ids.add(person_id)
            if sustained_low_evidence(person, behavior_config):
                streaks[person_id] = streaks.get(person_id, 0) + 1
            else:
                streaks[person_id] = 0
            person["low_evidence_streak"] = streaks[person_id]
            if (
                streaks[person_id] >= behavior_config.live_min_consecutive
                and person.get("feedback_3class") in {"engaged", "highly_engaged"}
            ):
                person = apply_sustained_low_override(person, behavior_config)
                person["low_evidence_streak"] = streaks[person_id]
            output.append(person)
        for person_id in list(streaks):
            if person_id not in current_ids:
                streaks.pop(person_id, None)
        return output

    def _apply_live_person_head_away_streaks(
        self,
        session_id: str,
        individuals: Sequence[Mapping[str, object]],
        policy: NaturalConcernGuardPolicy,
    ) -> list[dict[str, object]]:
        """Require a moderate head turn to persist before showing checked out."""

        streaks = self._live_person_head_away_streaks.setdefault(session_id, {})
        output: list[dict[str, object]] = []
        current_ids = set()
        for row in individuals:
            person = dict(row)
            person_id = str(person.get("audience_member_id", ""))
            if not person_id:
                continue
            current_ids.add(person_id)
            if head_away_candidate_evidence(person, policy):
                streaks[person_id] = streaks.get(person_id, 0) + 1
            else:
                streaks[person_id] = 0
            person["head_away_evidence_streak"] = streaks[person_id]
            output.append(person)
        for person_id in list(streaks):
            if person_id not in current_ids:
                streaks.pop(person_id, None)
        return output

    def save_labels(
        self,
        session_id: str,
        labels: Sequence[Mapping[str, object]],
        individual_labels: Sequence[Mapping[str, object]] | None = None,
        reviewer_id: str | None = None,
    ) -> dict[str, object]:
        session_dir = self.session_dir(session_id)
        model_rows = _read_csv(session_dir / "model_windows.csv")
        raw_room_path = session_dir / "room_aggregate_windows.csv"
        guarded_room_path = session_dir / "room_aggregate_windows_natural_guard.csv"
        raw_room_rows = _read_csv(raw_room_path) if raw_room_path.exists() else []
        guarded_room_rows = _read_csv(guarded_room_path) if guarded_room_path.exists() else []
        pre_guard_room_evaluation_rows = raw_room_rows or model_rows
        room_evaluation_rows = guarded_room_rows or pre_guard_room_evaluation_rows
        raw_individual_path = session_dir / "individual_model_windows.csv"
        guarded_individual_path = session_dir / "individual_model_windows_natural_guard.csv"
        raw_individual_rows = _read_csv(raw_individual_path) if raw_individual_path.exists() else []
        guarded_individual_rows = _read_csv(guarded_individual_path) if guarded_individual_path.exists() else []
        individual_model_rows = guarded_individual_rows or raw_individual_rows
        cleaned = validate_labels(labels)
        cleaned_individual = validate_individual_labels(individual_labels or [])
        expected_room = {int(row["window_index"]) for row in room_evaluation_rows}
        labeled_room = {int(row["window_index"]) for row in cleaned}
        if expected_room and labeled_room != expected_room:
            missing = sorted(expected_room - labeled_room)
            raise ValueError(f"Every room window needs a label. Missing windows: {missing}")
        if individual_labels is not None:
            expected_people = {
                (int(row["window_index"]), str(row.get("audience_member_id", "")))
                for row in individual_model_rows
                if row.get("audience_member_id")
            }
            labeled_people = {
                (int(row["window_index"]), str(row.get("audience_member_id", "")))
                for row in cleaned_individual
            }
            if labeled_people != expected_people:
                missing = sorted(expected_people - labeled_people)
                unknown = sorted(labeled_people - expected_people)
                raise ValueError(
                    "Every tracked person needs a label. "
                    f"Missing: {missing[:5]}; unknown: {unknown[:5]}"
                )
        reviewer = normalize_reviewer_id(reviewer_id)
        review_dir = session_dir / "reviews" / reviewer
        review_dir.mkdir(parents=True, exist_ok=True)
        write_csv(review_dir / "room_labels.csv", cleaned)
        write_csv(review_dir / "individual_labels.csv", cleaned_individual)
        derived_room_labels = derive_room_labels_from_individual_labels(cleaned_individual)
        room_reference_labels = derived_room_labels or cleaned
        room_metrics = evaluate_room_aggregate(room_evaluation_rows, room_reference_labels)
        pre_guard_room_metrics = evaluate_room_aggregate(pre_guard_room_evaluation_rows, room_reference_labels)
        pooled_room_metrics = evaluate_labels(model_rows, room_reference_labels)
        manual_room_metrics = evaluate_labels(room_evaluation_rows, cleaned)
        individual_metrics = evaluate_individual_labels(individual_model_rows, cleaned_individual)
        pre_guard_individual_metrics = evaluate_individual_labels(raw_individual_rows, cleaned_individual)
        write_csv(review_dir / "derived_room_labels.csv", derived_room_labels)
        (review_dir / "room_label_eval.json").write_text(json.dumps(room_metrics, indent=2), encoding="utf-8")
        (review_dir / "room_label_eval_pre_guard.json").write_text(
            json.dumps(pre_guard_room_metrics, indent=2),
            encoding="utf-8",
        )
        (review_dir / "manual_room_label_eval.json").write_text(
            json.dumps(manual_room_metrics, indent=2),
            encoding="utf-8",
        )
        (review_dir / "pooled_room_label_eval.json").write_text(
            json.dumps(pooled_room_metrics, indent=2),
            encoding="utf-8",
        )
        (review_dir / "individual_label_eval.json").write_text(json.dumps(individual_metrics, indent=2), encoding="utf-8")
        (review_dir / "individual_label_eval_pre_guard.json").write_text(
            json.dumps(pre_guard_individual_metrics, indent=2),
            encoding="utf-8",
        )
        state = self.read_state(session_id)
        primary_reviewer = str(state.get("primary_reviewer_id", "") or reviewer)
        state["primary_reviewer_id"] = primary_reviewer
        if reviewer == primary_reviewer:
            write_csv(session_dir / "human_labels.csv", cleaned)
            write_csv(session_dir / "individual_human_labels.csv", cleaned_individual)
            write_csv(session_dir / "human_room_aggregate_labels.csv", derived_room_labels)
            (session_dir / "label_eval.json").write_text(json.dumps(room_metrics, indent=2), encoding="utf-8")
            (session_dir / "room_aggregate_label_eval.json").write_text(
                json.dumps(room_metrics, indent=2),
                encoding="utf-8",
            )
            (session_dir / "room_aggregate_label_eval_pre_guard.json").write_text(
                json.dumps(pre_guard_room_metrics, indent=2),
                encoding="utf-8",
            )
            (session_dir / "pooled_room_label_eval.json").write_text(
                json.dumps(pooled_room_metrics, indent=2),
                encoding="utf-8",
            )
            (session_dir / "manual_room_label_eval.json").write_text(
                json.dumps(manual_room_metrics, indent=2),
                encoding="utf-8",
            )
            (session_dir / "individual_label_eval.json").write_text(
                json.dumps(individual_metrics, indent=2),
                encoding="utf-8",
            )
            (session_dir / "individual_label_eval_pre_guard.json").write_text(
                json.dumps(pre_guard_individual_metrics, indent=2),
                encoding="utf-8",
            )
        state["status"] = "labeled"
        state["labels"] = {
            "count": len(cleaned),
            "individual_count": len(cleaned_individual),
            "path": str(session_dir / "human_labels.csv"),
        }
        reviews = state.get("reviews")
        if not isinstance(reviews, dict):
            reviews = {}
        review_record = {
            "reviewer_id": reviewer,
            "room_label_count": len(cleaned),
            "individual_label_count": len(cleaned_individual),
            "room_metrics": room_metrics,
            "pre_guard_room_metrics": pre_guard_room_metrics,
            "pooled_room_metrics": pooled_room_metrics,
            "manual_room_metrics": manual_room_metrics,
            "individual_metrics": individual_metrics,
            "pre_guard_individual_metrics": pre_guard_individual_metrics,
            "artifacts": {
                "room_labels.csv": str(review_dir / "room_labels.csv"),
                "individual_labels.csv": str(review_dir / "individual_labels.csv"),
                "derived_room_labels.csv": str(review_dir / "derived_room_labels.csv"),
                "room_label_eval.json": str(review_dir / "room_label_eval.json"),
                "room_label_eval_pre_guard.json": str(review_dir / "room_label_eval_pre_guard.json"),
                "pooled_room_label_eval.json": str(review_dir / "pooled_room_label_eval.json"),
                "manual_room_label_eval.json": str(review_dir / "manual_room_label_eval.json"),
                "individual_label_eval.json": str(review_dir / "individual_label_eval.json"),
                "individual_label_eval_pre_guard.json": str(
                    review_dir / "individual_label_eval_pre_guard.json"
                ),
            },
        }
        reviews[reviewer] = review_record
        state["reviews"] = reviews
        state["latest_review"] = review_record
        state["metrics"] = room_metrics if reviewer == primary_reviewer else state.get("metrics", room_metrics)
        agreement = evaluate_reviewer_agreement(session_dir, sorted(reviews))
        state["reviewer_agreement"] = agreement
        (session_dir / "reviewer_agreement.json").write_text(json.dumps(agreement, indent=2), encoding="utf-8")
        self._write_state(session_id, state)
        return state

    def refresh_room_aggregation(
        self,
        session_id: str,
        natural_guard_path: str | Path | None = None,
    ) -> dict[str, object]:
        """Rebuild raw and guarded room summaries from saved person predictions."""

        session_dir = self.session_dir(session_id)
        pooled_rows = _read_csv(session_dir / "model_windows.csv")
        raw_individual_rows = _read_csv(session_dir / "individual_model_windows.csv")
        if not pooled_rows or not raw_individual_rows:
            raise ValueError("Room aggregation requires pooled and individual model windows.")
        raw_room_rows = aggregate_room_timeline(pooled_rows, raw_individual_rows)
        write_csv(session_dir / "room_aggregate_windows.csv", raw_room_rows)

        state = self.read_state(session_id)
        analysis = state.get("analysis")
        analysis_record = dict(analysis) if isinstance(analysis, Mapping) else {}
        config_data = analysis_record.get("config")
        analysis_config = AppAnalysisConfig.from_mapping(config_data if isinstance(config_data, Mapping) else {})
        selected_guard_path = natural_guard_path or analysis_config.natural_guard_path
        natural_guard = self._natural_guard_for(selected_guard_path)
        if natural_guard_path is not None:
            config_record = dict(config_data) if isinstance(config_data, Mapping) else {}
            config_record["natural_guard_path"] = str(natural_guard_path)
            analysis_record["config"] = config_record
        individual_rows = apply_natural_concern_guard_rows(raw_individual_rows, natural_guard)
        room_rows = aggregate_room_timeline(pooled_rows, individual_rows)
        write_csv(session_dir / "individual_model_windows_natural_guard.csv", individual_rows)
        write_csv(session_dir / "room_aggregate_windows_natural_guard.csv", room_rows)
        room_summary = summarize_timeline(room_rows)
        pre_guard_room_summary = summarize_timeline(raw_room_rows)
        pooled_summary = summarize_timeline(pooled_rows)

        summary_path = session_dir / "summary.json"
        summary_data: dict[str, object] = {}
        if summary_path.exists() and summary_path.stat().st_size:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                summary_data = loaded
        summary_data["room_aggregate_windows"] = room_rows
        summary_data["individual_windows"] = individual_rows
        summary_data["summary"] = room_summary
        summary_data["pre_guard_room_summary"] = pre_guard_room_summary
        summary_data["pooled_summary"] = pooled_summary
        summary_data["natural_guard"] = natural_guard.to_dict()
        write_json(summary_path, summary_data)

        analysis_record["room_aggregate_window_count"] = len(room_rows)
        analysis_record["summary"] = room_summary
        analysis_record["pre_guard_room_summary"] = pre_guard_room_summary
        analysis_record["pooled_summary"] = pooled_summary
        analysis_record["natural_guard"] = natural_guard.to_dict()
        analysis_record["artifacts"] = _artifact_paths(session_dir)
        state["analysis"] = analysis_record

        reviews = state.get("reviews")
        review_records = dict(reviews) if isinstance(reviews, Mapping) else {}
        primary_reviewer = str(state.get("primary_reviewer_id", ""))
        for reviewer_id, existing in list(review_records.items()):
            review_dir = session_dir / "reviews" / str(reviewer_id)
            room_labels = _read_csv(review_dir / "room_labels.csv")
            if not room_labels:
                continue
            individual_labels = _read_csv(review_dir / "individual_labels.csv")
            derived_room_labels = derive_room_labels_from_individual_labels(individual_labels)
            room_reference_labels = derived_room_labels or room_labels
            room_metrics = evaluate_room_aggregate(room_rows, room_reference_labels)
            pre_guard_room_metrics = evaluate_room_aggregate(raw_room_rows, room_reference_labels)
            pooled_metrics = evaluate_labels(pooled_rows, room_reference_labels)
            manual_room_metrics = evaluate_labels(room_rows, room_labels)
            individual_metrics = evaluate_individual_labels(individual_rows, individual_labels)
            pre_guard_individual_metrics = evaluate_individual_labels(raw_individual_rows, individual_labels)
            write_csv(review_dir / "derived_room_labels.csv", derived_room_labels)
            (review_dir / "room_label_eval.json").write_text(json.dumps(room_metrics, indent=2), encoding="utf-8")
            (review_dir / "room_label_eval_pre_guard.json").write_text(
                json.dumps(pre_guard_room_metrics, indent=2),
                encoding="utf-8",
            )
            (review_dir / "pooled_room_label_eval.json").write_text(
                json.dumps(pooled_metrics, indent=2),
                encoding="utf-8",
            )
            (review_dir / "manual_room_label_eval.json").write_text(
                json.dumps(manual_room_metrics, indent=2),
                encoding="utf-8",
            )
            (review_dir / "individual_label_eval.json").write_text(
                json.dumps(individual_metrics, indent=2),
                encoding="utf-8",
            )
            (review_dir / "individual_label_eval_pre_guard.json").write_text(
                json.dumps(pre_guard_individual_metrics, indent=2),
                encoding="utf-8",
            )
            record = dict(existing) if isinstance(existing, Mapping) else {}
            record["room_metrics"] = room_metrics
            record["pre_guard_room_metrics"] = pre_guard_room_metrics
            record["pooled_room_metrics"] = pooled_metrics
            record["manual_room_metrics"] = manual_room_metrics
            record["individual_metrics"] = individual_metrics
            record["pre_guard_individual_metrics"] = pre_guard_individual_metrics
            artifacts = record.get("artifacts")
            artifact_record = dict(artifacts) if isinstance(artifacts, Mapping) else {}
            artifact_record["derived_room_labels.csv"] = str(review_dir / "derived_room_labels.csv")
            artifact_record["room_label_eval.json"] = str(review_dir / "room_label_eval.json")
            artifact_record["room_label_eval_pre_guard.json"] = str(
                review_dir / "room_label_eval_pre_guard.json"
            )
            artifact_record["pooled_room_label_eval.json"] = str(review_dir / "pooled_room_label_eval.json")
            artifact_record["manual_room_label_eval.json"] = str(review_dir / "manual_room_label_eval.json")
            artifact_record["individual_label_eval.json"] = str(review_dir / "individual_label_eval.json")
            artifact_record["individual_label_eval_pre_guard.json"] = str(
                review_dir / "individual_label_eval_pre_guard.json"
            )
            record["artifacts"] = artifact_record
            review_records[str(reviewer_id)] = record
            if str(reviewer_id) == primary_reviewer:
                state["metrics"] = room_metrics
                write_csv(session_dir / "human_room_aggregate_labels.csv", derived_room_labels)
                (session_dir / "label_eval.json").write_text(json.dumps(room_metrics, indent=2), encoding="utf-8")
                (session_dir / "room_aggregate_label_eval.json").write_text(
                    json.dumps(room_metrics, indent=2),
                    encoding="utf-8",
                )
                (session_dir / "room_aggregate_label_eval_pre_guard.json").write_text(
                    json.dumps(pre_guard_room_metrics, indent=2),
                    encoding="utf-8",
                )
                (session_dir / "pooled_room_label_eval.json").write_text(
                    json.dumps(pooled_metrics, indent=2),
                    encoding="utf-8",
                )
                (session_dir / "manual_room_label_eval.json").write_text(
                    json.dumps(manual_room_metrics, indent=2),
                    encoding="utf-8",
                )
                (session_dir / "individual_label_eval.json").write_text(
                    json.dumps(individual_metrics, indent=2),
                    encoding="utf-8",
                )
                (session_dir / "individual_label_eval_pre_guard.json").write_text(
                    json.dumps(pre_guard_individual_metrics, indent=2),
                    encoding="utf-8",
                )
        state["reviews"] = review_records
        latest = state.get("latest_review")
        if isinstance(latest, Mapping):
            latest_id = str(latest.get("reviewer_id", ""))
            if latest_id in review_records:
                state["latest_review"] = review_records[latest_id]
        analysis_record["artifacts"] = _artifact_paths(session_dir)
        state["analysis"] = analysis_record
        self._write_state(session_id, state)
        return state

    def refresh_natural_concern_guard(
        self,
        session_id: str,
        policy_path: str | Path | None = None,
    ) -> dict[str, object]:
        """Reapply the versioned guard to saved raw predictions without reanalysis."""

        return self.refresh_room_aggregation(session_id, natural_guard_path=policy_path)

    def artifact_path(self, session_id: str, artifact: str) -> Path:
        allowed = {
            "recording.webm",
            "recording.mp4",
            "model_windows.csv",
            "individual_model_windows.csv",
            "individual_model_windows_natural_guard.csv",
            "room_aggregate_windows.csv",
            "room_aggregate_windows_natural_guard.csv",
            "human_labels.csv",
            "individual_human_labels.csv",
            "human_room_aggregate_labels.csv",
            "summary.json",
            "label_eval.json",
            "room_aggregate_label_eval.json",
            "room_aggregate_label_eval_pre_guard.json",
            "pooled_room_label_eval.json",
            "manual_room_label_eval.json",
            "individual_label_eval.json",
            "individual_label_eval_pre_guard.json",
            "reviewer_agreement.json",
            "contact_sheet.jpg",
            "presenter_display.html",
            "session.json",
            "participant.json",
        }
        if artifact not in allowed:
            raise FileNotFoundError(f"Unsupported artifact: {artifact}")
        path = self.session_dir(session_id) / artifact
        if not path.exists():
            raise FileNotFoundError(f"Artifact not found: {artifact}")
        return path

    def person_thumbnail_path(self, session_id: str, filename: str) -> Path:
        if not re.fullmatch(r"window_\d{3}_person_\d+\.jpg", str(filename)):
            raise FileNotFoundError("Unsupported person thumbnail.")
        path = self.session_dir(session_id) / "person_thumbnails" / filename
        if not path.exists():
            raise FileNotFoundError(f"Person thumbnail not found: {filename}")
        return path

    def review_artifact_path(self, session_id: str, reviewer_id: str, artifact: str) -> Path:
        reviewer = normalize_reviewer_id(reviewer_id)
        allowed = {
            "room_labels.csv",
            "individual_labels.csv",
            "derived_room_labels.csv",
            "room_label_eval.json",
            "room_label_eval_pre_guard.json",
            "pooled_room_label_eval.json",
            "manual_room_label_eval.json",
            "individual_label_eval.json",
            "individual_label_eval_pre_guard.json",
        }
        if artifact not in allowed:
            raise FileNotFoundError(f"Unsupported review artifact: {artifact}")
        path = self.session_dir(session_id) / "reviews" / reviewer / artifact
        if not path.exists():
            raise FileNotFoundError(f"Review artifact not found: {artifact}")
        return path

    def _try_convert_to_mp4(self, source: Path) -> Path | None:
        target = source.with_suffix(".mp4")
        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            command = [ffmpeg, "-y", "-i", str(source), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(target)]
            subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            if target.exists() and target.stat().st_size > 0:
                return target
        except Exception:
            target.unlink(missing_ok=True)
        return None

    def _write_state(self, session_id: str, state: Mapping[str, object]) -> None:
        path = self.session_dir(session_id, must_exist=False) / "session.json"
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _live_person_center(row: Mapping[str, object]) -> tuple[float, float]:
    """Read a normalized face center from a live-person result safely."""

    return (
        _safe_float(row.get("bbox_center_x", 0.5)),
        _safe_float(row.get("bbox_center_y", 0.5)),
    )


def summarize_live_audience(individuals: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Return equal-weight room engagement plus separate concern counts."""

    summary = aggregate_individual_room_feedback(individuals)
    summary["title"] = str(summary.get("room_title", "Room average unavailable"))
    summary["message"] = str(summary.get("policy_message", "Observe another moment."))
    return summary


def derive_room_labels_from_individual_labels(
    individual_labels: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Derive an equal-weight room reference from human person labels."""

    by_window: dict[int, list[Mapping[str, object]]] = {}
    unclear_by_window: dict[int, int] = {}
    for row in individual_labels:
        index = int(row.get("window_index", 0))
        label = str(row.get("label", ""))
        if label == "unclear":
            unclear_by_window[index] = unclear_by_window.get(index, 0) + 1
            by_window.setdefault(index, [])
            continue
        if label in LABELS_3CLASS:
            by_window.setdefault(index, []).append(
                {
                    "feedback_3class": label,
                    "confidence": 1.0,
                    "policy_status": "show_feedback",
                }
            )
    output: list[dict[str, object]] = []
    for index in sorted(by_window):
        aggregate = aggregate_individual_room_feedback(by_window[index])
        level = str(aggregate.get("room_engagement_level", "unclear"))
        output.append(
            {
                "window_index": index,
                "label": level,
                "room_engagement_score": aggregate.get("room_engagement_score", 0.0),
                "visible_labeled_people": aggregate.get("visible_people", 0),
                "unclear_people": unclear_by_window.get(index, 0),
                "low_re_engage_count": aggregate.get("low_re_engage_count", 0),
                "confused_count": aggregate.get("confused_count", 0),
                "engaged_count": aggregate.get("engaged_count", 0),
                "highly_engaged_count": aggregate.get("highly_engaged_count", 0),
            }
        )
    return output


def validate_labels(labels: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    cleaned = []
    for item in labels:
        if "window_index" not in item:
            raise ValueError("Each label must include window_index.")
        label = str(item.get("label", ""))
        if label not in LABELS_WITH_UNCLEAR:
            raise ValueError(f"Unsupported label: {label!r}")
        cleaned.append(
            {
                "window_index": int(item["window_index"]),
                "label": label,
                "notes": str(item.get("notes", "")),
            }
        )
    return sorted(cleaned, key=lambda row: int(row["window_index"]))


def validate_individual_labels(labels: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Validate one human label for each tracked person and time window."""

    cleaned: list[dict[str, object]] = []
    seen: set[tuple[int, str]] = set()
    for item in labels:
        if "window_index" not in item:
            raise ValueError("Each individual label must include window_index.")
        person_id = str(item.get("audience_member_id", "")).strip()
        if not re.fullmatch(r"person_\d+", person_id):
            raise ValueError(f"Unsupported audience member id: {person_id!r}")
        label = str(item.get("label", ""))
        if label not in LABELS_WITH_UNCLEAR:
            raise ValueError(f"Unsupported label: {label!r}")
        key = (int(item["window_index"]), person_id)
        if key in seen:
            raise ValueError(f"Duplicate individual label for window {key[0]} and {person_id}.")
        seen.add(key)
        cleaned.append(
            {
                "window_index": key[0],
                "audience_member_id": person_id,
                "display_name": str(item.get("display_name", person_id.replace("_", " ").title())),
                "label": label,
                "notes": str(item.get("notes", "")),
            }
        )
    return sorted(cleaned, key=lambda row: (int(row["window_index"]), str(row["audience_member_id"])))


def normalize_reviewer_id(value: str | None) -> str:
    """Return a filesystem-safe reviewer code without exposing other reviews."""

    raw = str(value or "reviewer_1").strip()
    cleaned = re.sub(r"\s+", "_", raw)
    if not cleaned:
        return "reviewer_1"
    if len(cleaned) > 40:
        raise ValueError("Reviewer ID must be 40 characters or fewer.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", cleaned):
        raise ValueError("Reviewer ID can only use letters, numbers, spaces, dashes, and underscores.")
    return cleaned


def manual_participant_record(value: str | None) -> dict[str, object] | None:
    """Return a saved participant record for a manually entered id."""
    participant_id = normalize_manual_participant_id(value)
    if not participant_id:
        return None
    return {
        "auto_participant_id": participant_id,
        "manual_participant_id": participant_id,
        "participant_source": "manual",
        "match_status": "manual",
        "match_similarity": 1.0,
        "match_threshold": "",
        "method": "manual_entry",
        "face_signature_status": "not_used",
        "face_signature_reason": "manual participant id provided",
    }


def normalize_manual_participant_id(value: str | None) -> str:
    """Normalize and validate an optional participant id from the app."""
    if value is None:
        return ""
    cleaned = re.sub(r"\s+", "_", str(value).strip())
    if not cleaned:
        return ""
    if len(cleaned) > 40:
        raise ValueError("Participant ID must be 40 characters or fewer.")
    if not all(char.isalnum() or char in {"_", "-"} for char in cleaned):
        raise ValueError("Participant ID can only use letters, numbers, spaces, dashes, and underscores.")
    return cleaned


def normalize_session_purpose(value: str | None) -> str:
    """Normalize and validate the app workflow mode saved with a session."""
    purpose = str(value or "demo").strip().lower()
    if not purpose:
        return "demo"
    if purpose not in SESSION_PURPOSES:
        raise ValueError(f"Unknown session purpose: {value!r}")
    return purpose


def evaluate_labels(model_rows: Sequence[Mapping[str, object]], human_labels: Sequence[Mapping[str, object]]) -> dict[str, object]:
    by_window = {int(row["window_index"]): row for row in model_rows}
    joined = []
    unclear = 0
    dangerous_misses = 0
    abstained = 0
    shown = 0
    for label in human_labels:
        human = str(label["label"])
        if human == "unclear":
            unclear += 1
            continue
        model = by_window.get(int(label["window_index"]))
        if not model:
            continue
        pred = str(model.get("feedback_3class", ""))
        status = str(model.get("policy_status", ""))
        if status == "show_feedback":
            shown += 1
        else:
            abstained += 1
        if human == "low_re_engage" and status == "show_feedback" and pred in {"confused", "engaged", "highly_engaged"}:
            dangerous_misses += 1
        joined.append({"true": human, "pred": pred, "policy_status": status})
    metrics = _classification_metrics(joined, LABELS_3CLASS)
    metrics.update(
        {
            "labeled_windows": len(human_labels),
            "evaluated_windows": len(joined),
            "unclear_windows": unclear,
            "shown_windows": shown,
            "abstained_windows": abstained,
            "abstention_rate": round(abstained / len(joined), 8) if joined else 0.0,
            "dangerous_misses": dangerous_misses,
        }
    )
    return metrics


def evaluate_room_aggregate(
    model_rows: Sequence[Mapping[str, object]],
    human_room_labels: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Evaluate categorical agreement and continuous room-average error."""

    metrics = evaluate_labels(model_rows, human_room_labels)
    by_window = {int(row["window_index"]): row for row in model_rows}
    score_errors: list[float] = []
    signed_errors: list[float] = []
    low_count_errors: list[float] = []
    confused_count_errors: list[float] = []
    for human in human_room_labels:
        if str(human.get("label", "")) == "unclear":
            continue
        model = by_window.get(int(human["window_index"]))
        if not model:
            continue
        predicted_score = _safe_float(model.get("room_engagement_score", 0.0))
        human_score = _safe_float(human.get("room_engagement_score", 0.0))
        error = predicted_score - human_score
        signed_errors.append(error)
        score_errors.append(abs(error))
        low_count_errors.append(
            abs(_safe_float(model.get("low_re_engage_count", 0.0)) - _safe_float(human.get("low_re_engage_count", 0.0)))
        )
        confused_count_errors.append(
            abs(_safe_float(model.get("confused_count", 0.0)) - _safe_float(human.get("confused_count", 0.0)))
        )
    count = len(score_errors)
    metrics.update(
        {
            "room_score_pairs": count,
            "room_engagement_mae": round(sum(score_errors) / count, 6) if count else 0.0,
            "room_engagement_rmse": round(math.sqrt(sum(error * error for error in signed_errors) / count), 6)
            if count
            else 0.0,
            "room_engagement_bias": round(sum(signed_errors) / count, 6) if count else 0.0,
            "room_within_half_point_rate": round(sum(error <= 0.5 for error in score_errors) / count, 6)
            if count
            else 0.0,
            "low_count_mae": round(sum(low_count_errors) / count, 6) if count else 0.0,
            "confused_count_mae": round(sum(confused_count_errors) / count, 6) if count else 0.0,
        }
    )
    return metrics


def evaluate_individual_labels(
    model_rows: Sequence[Mapping[str, object]],
    human_labels: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Evaluate tracked-person predictions against per-person human labels."""

    by_key = {
        (int(row["window_index"]), str(row.get("audience_member_id", ""))): row
        for row in model_rows
        if row.get("window_index") not in (None, "") and row.get("audience_member_id")
    }
    joined = []
    unclear = 0
    dangerous_misses = 0
    abstained = 0
    shown = 0
    for label in human_labels:
        human = str(label["label"])
        if human == "unclear":
            unclear += 1
            continue
        key = (int(label["window_index"]), str(label.get("audience_member_id", "")))
        model = by_key.get(key)
        if not model:
            continue
        pred = str(model.get("feedback_3class", ""))
        status = str(model.get("policy_status", ""))
        if status == "show_feedback":
            shown += 1
        else:
            abstained += 1
        if human == "low_re_engage" and status == "show_feedback" and pred in {"confused", "engaged", "highly_engaged"}:
            dangerous_misses += 1
        joined.append({"true": human, "pred": pred, "policy_status": status})
    metrics = _classification_metrics(joined, LABELS_3CLASS)
    metrics.update(
        {
            "labeled_individual_windows": len(human_labels),
            "evaluated_individual_windows": len(joined),
            "unclear_individual_windows": unclear,
            "shown_individual_windows": shown,
            "abstained_individual_windows": abstained,
            "abstention_rate": round(abstained / len(joined), 8) if joined else 0.0,
            "dangerous_misses": dangerous_misses,
        }
    )
    return metrics


def evaluate_reviewer_agreement(session_dir: Path, reviewer_ids: Sequence[str]) -> dict[str, object]:
    """Compute pairwise room and person agreement for independent reviewers."""

    pairs: list[dict[str, object]] = []
    reviewer_list = [normalize_reviewer_id(value) for value in reviewer_ids]
    for first_index, first_id in enumerate(reviewer_list):
        for second_id in reviewer_list[first_index + 1 :]:
            first_dir = session_dir / "reviews" / first_id
            second_dir = session_dir / "reviews" / second_id
            room_first = _read_csv(first_dir / "room_labels.csv")
            room_second = _read_csv(second_dir / "room_labels.csv")
            person_first = _read_csv(first_dir / "individual_labels.csv")
            person_second = _read_csv(second_dir / "individual_labels.csv")
            pairs.append(
                {
                    "reviewer_a": first_id,
                    "reviewer_b": second_id,
                    "room": _label_agreement(room_first, room_second, ("window_index",)),
                    "individual": _label_agreement(
                        person_first,
                        person_second,
                        ("window_index", "audience_member_id"),
                    ),
                }
            )
    return {"reviewer_count": len(reviewer_list), "reviewers": reviewer_list, "pairs": pairs}


def _label_agreement(
    first_rows: Sequence[Mapping[str, object]],
    second_rows: Sequence[Mapping[str, object]],
    key_fields: Sequence[str],
) -> dict[str, object]:
    def key(row: Mapping[str, object]) -> tuple[str, ...]:
        return tuple(str(row.get(field, "")) for field in key_fields)

    first = {key(row): str(row.get("label", "")) for row in first_rows}
    second = {key(row): str(row.get("label", "")) for row in second_rows}
    common = sorted(set(first) & set(second))
    labels_first = [first[item] for item in common]
    labels_second = [second[item] for item in common]
    if not common:
        return {"compared": 0, "agreement": 0.0, "cohen_kappa": 0.0}
    observed = sum(a == b for a, b in zip(labels_first, labels_second)) / len(common)
    expected = 0.0
    for label in LABELS_WITH_UNCLEAR:
        first_rate = labels_first.count(label) / len(common)
        second_rate = labels_second.count(label) / len(common)
        expected += first_rate * second_rate
    denominator = 1.0 - expected
    kappa = (observed - expected) / denominator if denominator > 1e-12 else (1.0 if observed == 1.0 else 0.0)
    return {
        "compared": len(common),
        "agreement": round(observed, 6),
        "cohen_kappa": round(kappa, 6),
    }


def _classification_metrics(rows: Sequence[Mapping[str, str]], labels: Sequence[str]) -> dict[str, object]:
    if not rows:
        return {"accuracy": 0.0, "macro_f1": 0.0, "per_class_f1": {label: 0.0 for label in labels}, "confusion_matrix": []}
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    correct = 0
    for row in rows:
        true = str(row["true"])
        pred = str(row["pred"])
        if true in index and pred in index:
            matrix[index[true]][index[pred]] += 1
        if true == pred:
            correct += 1
    per_class = {}
    for label, i in index.items():
        tp = matrix[i][i]
        fp = sum(matrix[row][i] for row in range(len(labels)) if row != i)
        fn = sum(matrix[i][col] for col in range(len(labels)) if col != i)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_class[label] = round((2 * precision * recall / (precision + recall)) if precision + recall else 0.0, 6)
    return {
        "accuracy": round(correct / len(rows), 6),
        "macro_f1": round(sum(per_class.values()) / len(labels), 6),
        "per_class_f1": per_class,
        "confusion_matrix": matrix,
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _write_person_thumbnails(session_dir: Path, records: Sequence[Mapping[str, object]]) -> None:
    if not records:
        return
    from PIL import Image

    output_dir = session_dir / "person_thumbnails"
    output_dir.mkdir(parents=True, exist_ok=True)
    for record in records:
        name = str(record.get("name", ""))
        image = record.get("image")
        if not re.fullmatch(r"window_\d{3}_person_\d+\.jpg", name) or image is None:
            continue
        thumbnail = Image.fromarray(image).convert("RGB")
        thumbnail.thumbnail((320, 320))
        thumbnail.save(output_dir / name, format="JPEG", quality=90, optimize=True)


def _artifact_paths(session_dir: Path) -> dict[str, str]:
    artifacts = {}
    for name in [
        "recording.webm",
        "recording.mp4",
        "model_windows.csv",
        "individual_model_windows.csv",
        "individual_model_windows_natural_guard.csv",
        "room_aggregate_windows.csv",
        "room_aggregate_windows_natural_guard.csv",
        "human_labels.csv",
        "individual_human_labels.csv",
        "human_room_aggregate_labels.csv",
        "summary.json",
        "label_eval.json",
        "room_aggregate_label_eval.json",
        "room_aggregate_label_eval_pre_guard.json",
        "pooled_room_label_eval.json",
        "manual_room_label_eval.json",
        "individual_label_eval.json",
        "individual_label_eval_pre_guard.json",
        "reviewer_agreement.json",
        "contact_sheet.jpg",
        "presenter_display.html",
        "participant.json",
    ]:
        path = session_dir / name
        if path.exists():
            artifacts[name] = str(path)
    return artifacts


def _valid_session_id(session_id: str) -> bool:
    if not session_id or len(session_id) > 80:
        return False
    return all(char.isalnum() or char in {"_", "-"} for char in session_id)
