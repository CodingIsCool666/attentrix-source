"""Local session management and room summaries for ATTENTRIX."""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from statistics import fmean, median
from threading import RLock
from time import perf_counter
from typing import Mapping, Protocol, Sequence

from tavc.signalroom.confusion_specialist import (
    ConfusionSpecialistProtocol,
    load_confusion_specialist,
)
from tavc.signalroom.product import (
    ATTENTRIX_PRODUCT_NAME,
    COMPUTE_PROFILE_ENV,
    LEGACY_COMPUTE_PROFILE_ENV,
    LEGACY_SESSION_ROOT_ENV,
    SESSION_ROOT_ENV,
)
from tavc.utils.filesystem import replace_with_retry


SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
SIGNALROOM_MODEL_VERSION = "classroom_v6_signalroom_live_v20"
SIGNALROOM_COMPUTE_PROFILE = "primary_hand_1440_q82"
SIGNALROOM_CALIBRATOR_RUNTIME = "calibrator_cache_batch_v1"
SIGNALROOM_COMPUTE_PROFILE_ENV = COMPUTE_PROFILE_ENV
SIGNALROOM_COMPUTE_PROFILES = {
    "baseline_full_1440_q82",
    SIGNALROOM_COMPUTE_PROFILE,
}
ALLOWED_STATES = ("highly_engaged", "engaged", "confused", "low_re_engage")
DEFAULT_SESSION_ROOT = Path(
    os.environ.get(
        SESSION_ROOT_ENV,
        os.environ.get(LEGACY_SESSION_ROOT_ENV, "results/attentrix_sessions"),
    )
).expanduser()
AUTO_FACE_CAPACITY_TIERS = (4, 16, 49)
RECORDING_MEDIA_TYPES = {"video/webm": "webm", "video/mp4": "mp4"}

# Public ATTENTRIX aliases point to the frozen research identifiers. The values
# remain unchanged so saved sessions and published evaluation evidence compare
# against the same model and runtime.
ATTENTRIX_MODEL_VERSION = SIGNALROOM_MODEL_VERSION
ATTENTRIX_COMPUTE_PROFILE = SIGNALROOM_COMPUTE_PROFILE
ATTENTRIX_CALIBRATOR_RUNTIME = SIGNALROOM_CALIBRATOR_RUNTIME


def active_signalroom_compute_profile() -> str:
    profile = os.environ.get(
        COMPUTE_PROFILE_ENV,
        os.environ.get(LEGACY_COMPUTE_PROFILE_ENV, SIGNALROOM_COMPUTE_PROFILE),
    ).strip()
    if profile not in SIGNALROOM_COMPUTE_PROFILES:
        allowed = ", ".join(sorted(SIGNALROOM_COMPUTE_PROFILES))
        raise ValueError(
            f"{SIGNALROOM_COMPUTE_PROFILE_ENV} must be one of: {allowed}"
        )
    return profile


@dataclass(frozen=True)
class SignalRoomSettings:
    """Validated settings for one live gallery session."""

    expected_participants: int = AUTO_FACE_CAPACITY_TIERS[0]
    participant_count_mode: str = "auto"
    capture_interval_seconds: float = 1.5
    source: str = "zoom_window"
    store_video: bool = False
    page_count: int = 1

    @classmethod
    def from_mapping(cls, data: Mapping[str, object] | None) -> "SignalRoomSettings":
        values = dict(data or {})
        default_mode = "fixed" if "expected_participants" in values else cls.participant_count_mode
        count_mode = str(values.get("participant_count_mode", default_mode) or default_mode).strip().lower()
        if count_mode not in {"auto", "fixed"}:
            raise ValueError("participant_count_mode must be auto or fixed.")
        expected = _as_int(values.get("expected_participants", cls.expected_participants), "expected_participants")
        if not 1 <= expected <= 49:
            raise ValueError("expected_participants must be between 1 and 49.")
        interval = _as_float(values.get("capture_interval_seconds", cls.capture_interval_seconds), "capture_interval_seconds")
        if not 0.75 <= interval <= 5.0:
            raise ValueError("capture_interval_seconds must be between 0.75 and 5.0.")
        source = str(values.get("source", cls.source) or cls.source).strip().lower()
        if source not in {"zoom_window", "demo", "uploaded_recording"}:
            raise ValueError("source must be zoom_window, demo, or uploaded_recording.")
        store_video = _as_bool(values.get("store_video", False))
        return cls(
            expected_participants=expected,
            participant_count_mode=count_mode,
            capture_interval_seconds=interval,
            source=source,
            store_video=store_video,
            page_count=1,
        )


@dataclass(frozen=True)
class SignalRoomLivePolicy:
    """Product-only temporal safeguards layered around the locked checkpoint."""

    recent_cue_hold_seconds: float = 4.5
    drift_visual_engaged_min: float = 0.85
    drift_side_yaw_min: float = 0.05
    drift_extreme_tilt_min: float = 0.60
    drift_down_pitch_min: float = 0.035
    drift_down_eye_closed_min: float = 0.25
    drift_strong_low_probability_min: float = 0.62
    drift_strong_low_margin: float = 0.30
    drift_strong_engaged_probability_max: float = 0.24
    drift_strong_eye_closed_min: float = 0.45
    drift_strong_motion_min: float = 0.08
    drift_strong_stability_min: float = 0.90
    drift_strong_static_motion_max: float = 0.015
    drift_checkpoint_following_forwardness_min: float = 0.62
    drift_recovery_min_consecutive: int = 2
    blank_stare_min_consecutive: int = 6
    blank_stare_exit_min_consecutive: int = 2
    blank_stare_low_probability_min: float = 0.58
    blank_stare_low_confusion_margin_min: float = 0.28
    blank_stare_low_engaged_margin_min: float = 0.25
    blank_stare_visual_engaged_min: float = 0.85
    blank_stare_forwardness_min: float = 0.85
    blank_stare_stability_min: float = 0.94
    blank_stare_motion_max: float = 0.006
    blank_stare_latest_yaw_max: float = 0.03
    blank_stare_latest_pitch_max: float = 0.035
    blank_stare_raw_pose_rate_min: float = 0.75
    blank_stare_head_tilt_max: float = 0.20
    blank_stare_eye_squint_min: float = 0.50
    blank_stare_eye_closed_min: float = 0.14
    blank_stare_smile_max: float = 0.01
    blank_stare_frown_max: float = 0.04
    blank_stare_brow_down_max: float = 0.08
    blank_stare_mouth_open_max: float = 0.18
    blank_stare_clear_low_probability_max: float = 0.44
    blank_stare_clear_engaged_probability_min: float = 0.50
    blank_stare_clear_quiet_low_probability_max: float = 0.40
    blank_stare_clear_quiet_engaged_probability_min: float = 0.29
    blank_stare_clear_quiet_confusion_probability_max: float = 0.44
    blank_stare_clear_eye_squint_delta_max: float = 0.10
    blank_stare_clear_eye_closed_delta_max: float = 0.16
    blank_stare_clear_motion_min: float = 0.015
    blank_stare_clear_smile_min: float = 0.02
    small_gallery_lookaway_latest_yaw_min: float = 0.10
    small_gallery_lookaway_mean_yaw_min: float = 0.08
    small_gallery_lookaway_pose_rate_min: float = 0.50
    small_gallery_lookaway_sustained_rate_min: float = 0.50
    small_gallery_vertical_latest_pitch_min: float = 0.035
    small_gallery_vertical_recent_pitch_min: float = 0.032
    small_gallery_vertical_sustained_rate_min: float = 0.50
    small_gallery_vertical_extreme_pitch_min: float = 0.050
    small_gallery_upward_peak_pitch_max: float = -0.025
    small_gallery_upward_recent_signed_mean_max: float = -0.015
    small_gallery_upward_buffered_pose_rate_min: float = 0.50
    small_gallery_profile_immediate_yaw_min: float = 0.115
    small_gallery_oblique_turn_latest_yaw_min: float = 0.035
    small_gallery_oblique_turn_recent_yaw_min: float = 0.035
    small_gallery_oblique_turn_tilt_min: float = 0.140
    small_gallery_oblique_turn_pose_rate_min: float = 0.25
    direct_gallery_symmetric_yaw_enabled: bool = False
    direct_gallery_side_latest_yaw_min: float = 0.045
    direct_gallery_side_recent_yaw_min: float = 0.042
    direct_gallery_side_pose_rate_min: float = 0.50
    gallery_posture_handoff_enabled: bool = False
    gallery_posture_handoff_hold_samples: int = 3
    gallery_side_continuation_latest_yaw_min: float = 0.030
    gallery_side_continuation_recent_yaw_min: float = 0.038
    gallery_upward_continuation_raw_pitch_min: float = 0.015
    gallery_upward_continuation_crop_pitch_min: float = 0.025
    gallery_upward_continuation_crop_pose_rate_min: float = 0.25
    small_gallery_crop_handoff_recent_yaw_min: float = 0.045
    small_gallery_crop_handoff_roll_min: float = 0.15
    small_gallery_crop_handoff_pose_rate_min: float = 0.25
    small_gallery_crop_handoff_low_probability_min: float = 0.40
    small_gallery_crop_handoff_low_margin: float = 0.08
    small_gallery_crop_handoff_engaged_probability_max: float = 0.35
    small_gallery_profile_drift_hold_samples: int = 2
    far_crop_face_area_max: float = 0.024
    far_crop_pose_rate_min: float = 0.25
    far_crop_lookaway_latest_yaw_min: float = 0.045
    far_crop_lookaway_recent_yaw_min: float = 0.035
    far_crop_vertical_latest_pitch_min: float = 0.035
    far_crop_vertical_recent_pitch_min: float = 0.028
    far_crop_personal_baseline_enabled: bool = False
    far_crop_relative_pose_enabled: bool = False
    far_crop_personal_baseline_yaw_max: float = 0.080
    far_crop_personal_baseline_pitch_max: float = 0.085
    far_crop_relative_screen_facing_yaw_max: float = 0.075
    far_crop_relative_screen_facing_pitch_max: float = 0.065
    far_crop_relative_lookaway_yaw_min: float = 0.065
    far_crop_relative_vertical_pitch_min: float = 0.040
    far_crop_uncalibrated_extreme_yaw_min: float = 0.120
    far_crop_uncalibrated_extreme_pitch_min: float = 0.100
    far_crop_uncalibrated_upward_enabled: bool = False
    far_crop_uncalibrated_upward_pitch_max: float = -0.045
    far_crop_uncalibrated_upward_recent_pitch_min: float = 0.040
    far_crop_uncalibrated_upward_pose_rate_min: float = 0.50
    far_crop_downward_relative_pitch_min: float = 0.015
    far_crop_downward_eye_closed_min: float = 0.60
    far_crop_downward_confusion_max: float = 0.20
    reliable_head_away_yaw_min: float = 0.090
    reliable_vertical_pitch_min: float = 0.045
    reliable_vertical_extreme_pitch_min: float = 0.055
    confusion_min_consecutive: int = 2
    confusion_exit_min_consecutive: int = 2
    confusion_hold_confidence_min: float = 0.52
    confusion_screen_facing_crop_yaw_max: float = 0.035
    confusion_screen_facing_crop_pitch_max: float = 0.032
    confusion_screen_facing_crop_gaze_x_max: float = 0.040
    confusion_screen_facing_crop_gaze_y_max: float = 0.038
    confusion_screen_facing_small_yaw_max: float = 0.060
    confusion_screen_facing_small_pitch_max: float = 0.055
    confusion_screen_facing_reliable_yaw_max: float = 0.060
    confusion_screen_facing_reliable_pitch_max: float = 0.060
    confusion_screen_facing_forwardness_min: float = 0.50
    confusion_immediate_drift_probability_min: float = 0.72
    confusion_continuation_strong_probability_min: float = 0.48
    confusion_continuation_strong_low_margin: float = 0.08
    confusion_continuation_strong_eye_squint_min: float = 0.43
    confusion_continuation_probability_min: float = 0.28
    confusion_continuation_low_margin: float = 0.20
    confusion_continuation_eye_squint_min: float = 0.52
    confusion_continuation_eye_closed_min: float = 0.30
    confusion_continuation_head_pitch_max: float = 0.06
    confusion_continuation_head_yaw_max: float = 0.04
    confusion_fallback_continuation_probability_min: float = 0.62
    confusion_fallback_continuation_margin_min: float = 0.25
    confusion_fallback_continuation_eye_closed_min: float = 0.25
    confusion_fallback_max_consecutive: int = 1
    confusion_clear_following_probability_max: float = 0.25
    confusion_clear_following_low_max: float = 0.30
    confusion_clear_following_engaged_min: float = 0.60
    confusion_clear_following_eye_squint_max: float = 0.20
    confusion_clear_following_eye_closed_max: float = 0.20
    confusion_clear_following_forwardness_min: float = 0.60
    confusion_probability_min: float = 0.24
    confusion_probability_low_margin: float = 0.08
    confusion_eye_squint_min: float = 0.28
    confusion_pose_motion_min: float = 0.03
    confusion_head_tilt_min: float = 0.15
    confusion_forwardness_min: float = 0.55
    confusion_forwardness_max: float = 0.88
    frontal_confusion_probability_min: float = 0.50
    frontal_confusion_probability_margin: float = 0.10
    frontal_confusion_eye_squint_min: float = 0.45
    frontal_confusion_eye_closed_min: float = 0.25
    frontal_confusion_eye_closed_max: float = 0.58
    frontal_confusion_pose_motion_min: float = 0.02
    frontal_confusion_head_pitch_max: float = 0.07
    frontal_confusion_head_yaw_max: float = 0.04
    tilted_confusion_probability_min: float = 0.38
    tilted_confusion_probability_low_margin: float = 0.055
    tilted_confusion_eye_squint_min: float = 0.17
    tilted_confusion_pose_motion_min: float = 0.03
    tilted_confusion_head_tilt_min: float = 0.15
    tilted_confusion_head_pitch_max: float = 0.05
    tilted_confusion_head_yaw_max: float = 0.035
    tilted_confusion_visual_engaged_min: float = 0.90
    static_tilt_confusion_visual_engaged_min: float = 0.90
    static_tilt_confusion_eye_squint_min: float = 0.55
    static_tilt_confusion_brow_down_min: float = 0.10
    static_tilt_confusion_smile_max: float = 0.05
    static_tilt_confusion_head_tilt_min: float = 0.30
    static_tilt_confusion_head_pitch_max: float = 0.05
    static_tilt_confusion_head_yaw_max: float = 0.04
    static_tilt_confusion_forwardness_min: float = 0.55
    static_tilt_confusion_forwardness_max: float = 0.88
    latest_confusion_head_tilt_min: float = 0.15
    latest_confusion_eye_squint_min: float = 0.25
    latest_confusion_eye_closed_min: float = 0.18
    latest_confusion_brow_down_min: float = 0.06
    latest_confusion_frown_min: float = 0.05
    latest_confusion_smile_max: float = 0.25
    latest_following_head_tilt_max: float = 0.10
    latest_following_eye_squint_max: float = 0.20
    latest_following_eye_closed_max: float = 0.22
    latest_following_brow_down_max: float = 0.08
    latest_following_frown_max: float = 0.05
    supported_confusion_hand_min: float = 0.40
    supported_confusion_probability_min: float = 0.30
    supported_confusion_eye_squint_min: float = 0.24
    supported_confusion_expression_min: float = 0.04
    head_support_min_consecutive: int = 2
    head_support_min: float = 0.45
    head_support_low_probability_min: float = 0.42
    head_support_low_margin: float = 0.08
    head_support_forwardness_max: float = 0.45
    head_support_head_down_pitch_min: float = 0.025
    head_support_eye_closed_min: float = 0.22
    high_engagement_min_consecutive: int = 2
    high_engagement_probability_min: float = 0.30
    high_engagement_raw_probability_min: float = 0.35
    high_engagement_smile_min: float = 0.02
    high_engagement_concern_probability_max: float = 0.45
    high_engagement_forwardness_min: float = 0.65
    high_engagement_stability_min: float = 0.50
    high_engagement_head_pitch_max: float = 0.02
    high_engagement_eye_closed_max: float = 0.45
    high_engagement_brow_down_max: float = 0.35
    downward_attention_head_pitch_min: float = 0.020
    downward_attention_eye_closed_min: float = 0.42
    downward_attention_brow_down_min: float = 0.35
    downward_attention_forwardness_max: float = 0.70
    downward_attention_head_tilt_max: float = 0.25
    deep_downward_attention_head_pitch_min: float = 0.021
    deep_downward_attention_forwardness_max: float = 0.645
    phone_gaze_head_pitch_min: float = 0.0175
    phone_gaze_forwardness_max: float = 0.73
    phone_gaze_eye_closed_min: float = 0.40
    phone_gaze_eye_squint_min: float = 0.60
    personal_baseline_min_samples: int = 3
    personal_baseline_max_samples: int = 5
    personal_baseline_close_face_area_min: float = 0.045
    personal_baseline_far_face_area_max: float = 0.022
    personal_baseline_yaw_max: float = 0.025
    personal_baseline_tilt_max: float = 0.15
    personal_baseline_latest_brow_down_max: float = 0.08
    personal_baseline_latest_frown_max: float = 0.05
    personal_baseline_pitch_max: float = 0.05
    personal_baseline_initial_low_max: float = 0.70
    personal_baseline_initial_confusion_max: float = 0.55
    personal_baseline_update_concern_max: float = 0.30
    personal_baseline_update_engaged_min: float = 0.50
    personal_relative_downward_pitch_min: float = 0.018
    personal_relative_downward_forwardness_drop_min: float = 0.08
    personal_relative_extreme_downward_pitch_min: float = 0.028
    personal_close_static_low_probability_min: float = 0.78
    close_warmup_downward_pitch_min: float = 0.045
    close_warmup_forwardness_max: float = 0.55
    personal_confusion_squint_delta_min: float = 0.08
    personal_confusion_eye_closed_delta_min: float = 0.08
    personal_confusion_brow_down_delta_min: float = 0.02
    personal_confusion_frown_delta_min: float = 0.03
    personal_confusion_tilt_delta_min: float = 0.10
    personal_relative_confusion_enabled: bool = False
    personal_confusion_probability_delta_min: float = 0.04
    personal_confusion_probability_min: float = 0.14
    personal_confusion_strong_probability_min: float = 0.18
    confusion_specialist_enabled: bool = False


class SignalRoomEngine(Protocol):
    """Small adapter surface between the product and the research pipeline."""

    def create_session(self) -> str: ...

    def prepare(self, session_id: str, settings: SignalRoomSettings) -> Mapping[str, object]: ...

    def analyze(
        self,
        session_id: str,
        image_bytes: bytes,
        settings: SignalRoomSettings,
    ) -> Mapping[str, object]: ...

    def release(self, session_id: str) -> None: ...


class ClassroomInferenceEngine:
    """Reuse the locked classroom inference checkpoint without changing it."""

    def __init__(self, root: str | Path) -> None:
        from tavc.app.sessions import ClassroomSessionManager

        self._manager = ClassroomSessionManager(root)

    def create_session(self) -> str:
        state = self._manager.create_session(session_purpose="demo")
        return str(state["session_id"])

    def prepare(self, session_id: str, settings: SignalRoomSettings) -> Mapping[str, object]:
        from tavc.signalroom.runtime_assets import ensure_runtime_assets

        ensure_runtime_assets(download_missing=False)
        return self._manager.prepare_live_analyzer(session_id, self._analysis_config(settings))

    def analyze(
        self,
        session_id: str,
        image_bytes: bytes,
        settings: SignalRoomSettings,
    ) -> Mapping[str, object]:
        return self._manager.analyze_live_frame(session_id, image_bytes, self._analysis_config(settings))

    def release(self, session_id: str) -> None:
        self._manager.release_live_analyzer(session_id)

    @staticmethod
    def _analysis_config(settings: SignalRoomSettings):
        from tavc.app.sessions import AppAnalysisConfig

        close_gallery = settings.expected_participants <= 4
        compute_profile = active_signalroom_compute_profile()
        return AppAnalysisConfig(
            frames_per_window=4,
            image_size=768 if close_gallery else 1024,
            max_faces=min(max(settings.expected_participants, 1), 49),
            preserve_aspect=True,
            mirror_ensemble=True,
            mirror_hand_ensemble=compute_profile == "baseline_full_1440_q82",
            live_frames_per_window=4,
            live_min_detection_rate=0.20,
            live_min_average_faces=0.20,
            live_min_current_faces=1.0,
            behavior_policy="balanced",
        )


class SignalRoomSessionManager:
    """Persist privacy-preserving live metrics and final reports."""

    def __init__(
        self,
        root: str | Path = DEFAULT_SESSION_ROOT,
        engine: SignalRoomEngine | None = None,
        live_policy: SignalRoomLivePolicy | None = None,
        live_policy_id: str | None = None,
        confusion_specialist: ConfusionSpecialistProtocol | None = None,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.engine = engine or ClassroomInferenceEngine(self.root)
        default_policy = SignalRoomLivePolicy()
        self.live_policy = live_policy or default_policy
        if live_policy_id is None:
            self.live_policy_id = (
                "live_v20" if self.live_policy == default_policy else "custom"
            )
        else:
            self.live_policy_id = str(live_policy_id).strip()
        if not self.live_policy_id:
            raise ValueError("live_policy_id must not be empty")
        if self.live_policy_id == "live_v20" and self.live_policy != default_policy:
            raise ValueError("a non-default policy cannot use the live_v20 policy_id")
        self.confusion_specialist = confusion_specialist
        if self.live_policy.confusion_specialist_enabled and self.confusion_specialist is None:
            self.confusion_specialist = load_confusion_specialist()
        self._recent_people: dict[str, dict[str, dict[str, object]]] = {}
        self._confusion_streaks: dict[str, dict[str, int]] = {}
        self._confusion_exit_streaks: dict[str, dict[str, int]] = {}
        self._confusion_fallback_streaks: dict[str, dict[str, int]] = {}
        self._confirmed_confusion: dict[str, set[str]] = {}
        self._drift_streaks: dict[str, dict[str, int]] = {}
        self._profile_drift_holds: dict[str, dict[str, int]] = {}
        self._blank_stare_streaks: dict[str, dict[str, int]] = {}
        self._blank_stare_exit_streaks: dict[str, dict[str, int]] = {}
        self._confirmed_blank_stares: dict[str, set[str]] = {}
        self._detector_capacities: dict[str, int] = {}
        self._head_support_streaks: dict[str, dict[str, int]] = {}
        self._high_engagement_streaks: dict[str, dict[str, int]] = {}
        self._personal_baselines: dict[str, dict[str, dict[str, object]]] = {}
        self._recording_upload_lock = RLock()
        self._recording_upload_claims: set[str] = set()

    def create_session(self, payload: Mapping[str, object] | None = None) -> dict[str, object]:
        settings = SignalRoomSettings.from_mapping(payload)
        session_id = self.engine.create_session()
        session_dir = self._session_dir(session_id, must_exist=False)
        session_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "session_id": session_id,
            "product": ATTENTRIX_PRODUCT_NAME,
            "model_version": SIGNALROOM_MODEL_VERSION,
            "compute_profile": active_signalroom_compute_profile(),
            "calibrator_runtime": SIGNALROOM_CALIBRATOR_RUNTIME,
            "policy_id": self.live_policy_id,
            "status": "ready",
            "created_at": _utc_now(),
            "finished_at": "",
            "settings": asdict(settings),
            "live_policy": asdict(self.live_policy),
            "detector_capacity": settings.expected_participants,
            "sample_count": 0,
            "latest_room": None,
            "privacy": {
                "video_retained": False,
                "audio_captured": False,
                "shared_audio_captured": False,
                "microphone_captured": False,
                "audio_analyzed": False,
                "participant_names_stored": False,
            },
        }
        self._write_state(session_id, state)
        self._recent_people.pop(session_id, None)
        self._confusion_streaks.pop(session_id, None)
        self._confusion_exit_streaks.pop(session_id, None)
        self._confusion_fallback_streaks.pop(session_id, None)
        self._confirmed_confusion.pop(session_id, None)
        self._drift_streaks.pop(session_id, None)
        self._profile_drift_holds.pop(session_id, None)
        self._blank_stare_streaks.pop(session_id, None)
        self._blank_stare_exit_streaks.pop(session_id, None)
        self._confirmed_blank_stares.pop(session_id, None)
        self._detector_capacities[session_id] = settings.expected_participants
        self._head_support_streaks.pop(session_id, None)
        self._high_engagement_streaks.pop(session_id, None)
        self._personal_baselines.pop(session_id, None)
        return state

    def read_session(self, session_id: str) -> dict[str, object]:
        return json.loads((self._session_dir(session_id) / "signalroom.json").read_text(encoding="utf-8"))

    def recording_upload_paths(self, session_id: str, content_type: str) -> tuple[Path, Path, str]:
        """Return safe temporary/final paths for an explicitly enabled local recording."""

        state = self.read_session(session_id)
        settings = SignalRoomSettings.from_mapping(_mapping(state.get("settings")))
        if not settings.store_video:
            raise ValueError("Local review recording is not enabled for this session.")
        if str(state.get("status", "")) == "finished":
            raise ValueError("The session is already finished.")
        if state.get("recording"):
            raise ValueError("A review recording is already saved for this session.")
        normalized_type = str(content_type or "").split(";", 1)[0].strip().lower()
        extension = RECORDING_MEDIA_TYPES.get(normalized_type)
        if extension is None:
            raise ValueError("Review recordings must use WebM or MP4 video.")
        session_dir = self._session_dir(session_id)
        final_path = session_dir / f"review_recording.{extension}"
        temporary_path = session_dir / f"review_recording.{extension}.uploading"
        return temporary_path, final_path, normalized_type

    def claim_recording_upload(
        self,
        session_id: str,
        content_type: str,
    ) -> tuple[Path, Path, str]:
        """Reserve one session upload before an async request starts writing."""

        with self._recording_upload_lock:
            if session_id in self._recording_upload_claims:
                raise ValueError(
                    "A recording upload is already in progress for this session."
                )
            paths = self.recording_upload_paths(session_id, content_type)
            self._recording_upload_claims.add(session_id)
            return paths

    def release_recording_upload(self, session_id: str) -> None:
        """Release a recording upload reservation after success or failure."""

        with self._recording_upload_lock:
            self._recording_upload_claims.discard(session_id)

    def register_recording(
        self,
        session_id: str,
        content_type: str,
        size_bytes: int,
        duration_seconds: float,
        timeline_offset_seconds: float = 0.0,
        analysis_crop: Mapping[str, object] | None = None,
        audio_captured: bool = False,
        shared_audio_captured: bool = False,
        microphone_captured: bool = False,
    ) -> dict[str, object]:
        """Register a completed local replay and update its privacy receipt."""

        _, final_path, normalized_type = self.recording_upload_paths(session_id, content_type)
        size = int(size_bytes)
        duration = float(duration_seconds)
        if size <= 0 or not final_path.is_file() or final_path.stat().st_size != size:
            raise ValueError("The saved review recording is incomplete.")
        if not isfinite(duration) or not 0.0 <= duration <= 24 * 60 * 60:
            raise ValueError("Recording duration must be between 0 and 24 hours.")
        timeline_offset = float(timeline_offset_seconds)
        if not isfinite(timeline_offset) or not 0.0 <= timeline_offset <= 60.0:
            raise ValueError("Recording timeline offset must be between 0 and 60 seconds.")
        crop_values = dict(analysis_crop or {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0})
        crop = {
            key: round(float(crop_values.get(key, default)), 6)
            for key, default in (("x", 0.0), ("y", 0.0), ("width", 1.0), ("height", 1.0))
        }
        if (
            not all(isfinite(value) for value in crop.values())
            or crop["x"] < 0.0
            or crop["y"] < 0.0
            or crop["width"] < 0.08
            or crop["height"] < 0.08
            or crop["x"] + crop["width"] > 1.000001
            or crop["y"] + crop["height"] > 1.000001
        ):
            raise ValueError("Recording analysis crop must stay inside the video frame.")
        state = self.read_session(session_id)
        source = str(_mapping(state.get("settings")).get("source", "")).strip().lower()
        uploaded_recording = source == "uploaded_recording"
        captured_shared_audio = bool(shared_audio_captured)
        captured_microphone = bool(microphone_captured)
        captured_audio = bool(
            audio_captured or captured_shared_audio or captured_microphone
        )
        metadata = {
            "filename": final_path.name,
            "content_type": normalized_type,
            "size_bytes": size,
            "duration_seconds": round(duration, 3),
            "timeline_offset_seconds": round(timeline_offset, 3),
            "analysis_crop": crop,
            "audio_captured": captured_audio,
            "shared_audio_captured": captured_shared_audio,
            "microphone_captured": captured_microphone,
            "audio_analyzed": False,
            "source_media_preserved": uploaded_recording,
            "saved_at": _utc_now(),
        }
        metadata_path = self._session_dir(session_id) / "recording_metadata.json"
        metadata_temporary = metadata_path.with_suffix(".tmp")
        metadata_temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        replace_with_retry(metadata_temporary, metadata_path)
        privacy = {
            **dict(_mapping(state.get("privacy"))),
            "video_retained": True,
            "audio_captured": captured_audio,
            "shared_audio_captured": captured_shared_audio,
            "microphone_captured": captured_microphone,
            "audio_analyzed": False,
            "source_media_preserved": uploaded_recording,
        }
        self._write_state(session_id, {**state, "privacy": privacy, "recording": metadata})
        return metadata

    def recording_path(self, session_id: str) -> tuple[Path, str]:
        """Return the validated local recording path and media type for replay."""

        state = self.read_session(session_id)
        metadata = _mapping(state.get("recording"))
        filename = str(metadata.get("filename", ""))
        content_type = str(metadata.get("content_type", "")).strip().lower()
        expected_extension = RECORDING_MEDIA_TYPES.get(content_type)
        if expected_extension is None or filename != f"review_recording.{expected_extension}":
            raise FileNotFoundError("This session does not have a replay recording.")
        path = self._session_dir(session_id) / filename
        if not path.is_file():
            raise FileNotFoundError("This session does not have a replay recording.")
        return path, content_type

    def review_payload(self, session_id: str) -> dict[str, object]:
        """Build a UI-safe replay view without exposing model diagnostics."""

        state = self.read_session(session_id)
        recording = dict(_mapping(state.get("recording")))
        if not recording:
            raise FileNotFoundError("This session does not have a replay recording.")
        self.recording_path(session_id)
        samples = [
            _project_review_sample(sample)
            for sample in self._read_samples(session_id)
        ]
        return {
            "session_id": session_id,
            "model_version": state.get("model_version", SIGNALROOM_MODEL_VERSION),
            "policy_id": state.get("policy_id", self.live_policy_id),
            "status": state.get("status", ""),
            "settings": {
                "source": _mapping(state.get("settings")).get("source", ""),
                "capture_interval_seconds": _mapping(state.get("settings")).get(
                    "capture_interval_seconds",
                    SignalRoomSettings.capture_interval_seconds,
                ),
            },
            "recording": recording,
            "recording_url": f"/api/sessions/{session_id}/recording",
            "samples": samples,
        }

    def finished_report(self, session_id: str) -> dict[str, object]:
        """Read the persisted report for a finished local session."""

        state = self.read_session(session_id)
        if str(state.get("status", "")) != "finished":
            raise FileNotFoundError("This Attentrix report is not ready.")
        path = self._session_dir(session_id) / "summary.json"
        if not path.is_file():
            raise FileNotFoundError("This Attentrix report is not ready.")
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError("The saved Attentrix report is invalid.")
        return report

    def prepare_session(self, session_id: str) -> dict[str, object]:
        state = self.read_session(session_id)
        settings = SignalRoomSettings.from_mapping(_mapping(state.get("settings")))
        effective_settings = self._effective_settings(session_id, settings, state)
        prepared = dict(self.engine.prepare(session_id, effective_settings))
        return {
            "session_id": session_id,
            "participant_count_mode": settings.participant_count_mode,
            "detector_capacity": effective_settings.expected_participants,
            **prepared,
        }

    def analyze_frame(
        self,
        session_id: str,
        image_bytes: bytes,
        captured_at: float,
        page_index: int = 1,
    ) -> dict[str, object]:
        if not image_bytes:
            raise ValueError("Submitted frame is empty.")
        state = self.read_session(session_id)
        if state.get("status") == "finished":
            raise ValueError("This Attentrix session has already finished.")
        settings = SignalRoomSettings.from_mapping(_mapping(state.get("settings")))
        effective_settings = self._effective_settings(session_id, settings, state)
        if not 1 <= int(page_index) <= settings.page_count:
            raise ValueError("page_index is outside the configured gallery page range.")
        analysis_started_at = perf_counter()
        raw = dict(self.engine.analyze(session_id, image_bytes, effective_settings))
        raw_individuals = raw.get("individuals")
        detected_count = _sequence_length(raw_individuals)
        next_detector_capacity = effective_settings.expected_participants
        if settings.participant_count_mode == "auto":
            next_detector_capacity = _next_auto_face_capacity(
                effective_settings.expected_participants,
                detected_count,
            )
        self._detector_capacities[session_id] = next_detector_capacity
        people = _sanitize_people(raw_individuals, float(captured_at), int(page_index))
        people = _deduplicate_signalroom_people(people, effective_settings.expected_participants)
        people = self._apply_personal_baselines(session_id, people)
        people = self._suppress_gaze_only_drift(people)
        people = self._score_confusion_specialist(people)
        people = self._apply_sustained_confusion(session_id, people)
        people = self._apply_supported_head_concern(session_id, people)
        people = self._apply_sustained_drift(session_id, people)
        people = self._apply_sustained_high_engagement(session_id, people)
        people = self._retain_recent_cues(session_id, people, float(captured_at))
        visible_people = sum(bool(person.get("visible_now", True)) for person in people)
        room_denominator = (
            effective_settings.expected_participants
            if settings.participant_count_mode == "fixed"
            else max(visible_people, 1)
        )
        room = aggregate_signalroom_snapshot(
            people,
            expected_participants=room_denominator,
            captured_at=float(captured_at),
            page_index=int(page_index),
        )
        room["participant_count_mode"] = settings.participant_count_mode
        room["detector_capacity"] = effective_settings.expected_participants
        sample = {
            "session_id": session_id,
            "sample_index": int(state.get("sample_count", 0)) + 1,
            "captured_at": round(float(captured_at), 3),
            "page_index": int(page_index),
            "people": people,
            "room": room,
            "diagnostics": {
                "frames_buffered": int(raw.get("frames_buffered", 0) or 0),
                "detector_backend": str(raw.get("detector_backend", "")),
                "detector_capacity": effective_settings.expected_participants,
                "next_detector_capacity": next_detector_capacity,
                "analysis_ms": round((perf_counter() - analysis_started_at) * 1000.0, 3),
            },
        }
        self._append_jsonl(self._session_dir(session_id) / "samples.jsonl", sample)
        next_state = {
            **state,
            "status": "live",
            "sample_count": sample["sample_index"],
            "latest_room": room,
            "detector_capacity": next_detector_capacity,
        }
        self._write_state(session_id, next_state)
        return sample

    def _effective_settings(
        self,
        session_id: str,
        settings: SignalRoomSettings,
        state: Mapping[str, object] | None = None,
    ) -> SignalRoomSettings:
        if settings.participant_count_mode != "auto":
            return settings
        persisted_capacity = _as_int(
            _mapping(state).get("detector_capacity", settings.expected_participants),
            "detector_capacity",
        )
        capacity = self._detector_capacities.get(
            session_id,
            persisted_capacity,
        )
        capacity = min(max(capacity, AUTO_FACE_CAPACITY_TIERS[0]), AUTO_FACE_CAPACITY_TIERS[-1])
        self._detector_capacities[session_id] = capacity
        return replace(settings, expected_participants=capacity)

    def _apply_personal_baselines(
        self,
        session_id: str,
        people: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        """Attach scale-local neutral pose and expression deltas to each current face."""

        baselines = self._personal_baselines.setdefault(session_id, {})
        output: list[dict[str, object]] = []
        for row in people:
            person = dict(row)
            key = str(person.get("participant_key", ""))
            band = _personal_baseline_band(person, self.live_policy)
            observation_family = _personal_baseline_observation_family(person)
            if not key or band == "unknown":
                person["signalroom_personal_baseline_ready"] = False
                person["signalroom_personal_baseline_samples"] = 0
                person["signalroom_personal_baseline_band"] = band
                person["signalroom_personal_baseline_family"] = observation_family
                output.append(person)
                continue

            baseline_key = f"{key}:{band}:{observation_family}"
            entry = baselines.get(baseline_key, {})
            stored_samples = entry.get("samples", ())
            samples = tuple(stored_samples) if isinstance(stored_samples, Sequence) else ()
            ready_before = len(samples) >= self.live_policy.personal_baseline_min_samples
            if _personal_baseline_candidate(
                person,
                self.live_policy,
                strict=ready_before,
            ):
                measurement = _personal_baseline_measurement(person)
                samples = (*samples, measurement)[-self.live_policy.personal_baseline_max_samples :]
                baselines[baseline_key] = {"samples": samples}

            ready = len(samples) >= self.live_policy.personal_baseline_min_samples
            person["signalroom_personal_baseline_ready"] = ready
            person["signalroom_personal_baseline_samples"] = len(samples)
            person["signalroom_personal_baseline_band"] = band
            person["signalroom_personal_baseline_family"] = observation_family
            if samples:
                neutral = {
                    name: float(median(float(sample[name]) for sample in samples))
                    for name in samples[0]
                }
                _attach_personal_baseline_deltas(person, neutral)
            output.append(person)
        return output

    def _suppress_gaze_only_drift(
        self,
        people: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        """Keep a downward eye gaze from masquerading as a turned-away head."""

        output: list[dict[str, object]] = []
        for row in people:
            person = dict(row)
            gaze_only = _gaze_only_drift_candidate(person, self.live_policy)
            close_warmup = _uncalibrated_close_drift_candidate(person, self.live_policy)
            calibrated_close = _calibrated_close_drift_candidate(person, self.live_policy)
            if gaze_only or close_warmup or calibrated_close:
                message = "No strong concern is visible. Continue at the current pace."
                engaged_confidence = min(
                    0.90,
                    max(
                        0.55,
                        _person_value(person, "calibrator_prob_engaged"),
                        _person_value(person, "prob_2"),
                    ),
                )
                person.update(
                    {
                        "pre_signalroom_feedback_3class": str(person.get("feedback_3class", "")),
                        "pre_signalroom_policy_status": str(person.get("policy_status", "")),
                        "feedback_3class": "engaged",
                        "feedback_binary": "continue",
                        "feedback_action": "continue",
                        "policy_status": "show_feedback",
                        "policy_message": message,
                        "presenter_message": message,
                        "confidence": round(engaged_confidence, 8),
                        "signalroom_decision": (
                            "suppressed_gaze_only_drift"
                            if gaze_only
                            else (
                                "suppressed_uncalibrated_close_drift"
                                if close_warmup
                                else "suppressed_calibrated_close_drift"
                            )
                        ),
                        "signalroom_reason": (
                            "forward head pose overruled a gaze-only head-away decision"
                            if gaze_only
                            else (
                                "close-range neutral calibration overruled an uncorroborated initial concern"
                                if close_warmup
                                else "the close-range neutral reference overruled an unchanged static-stare concern"
                            )
                        ),
                    }
                )
            output.append(person)
        return output

    def _score_confusion_specialist(
        self,
        people: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        """Attach an opt-in score without bypassing orientation or drift safeguards."""

        if not self.live_policy.confusion_specialist_enabled:
            return [dict(person) for person in people]
        if self.confusion_specialist is None:
            raise RuntimeError("confusion specialist policy requires a loaded model")
        output: list[dict[str, object]] = []
        for row in people:
            person = dict(row)
            score = float(self.confusion_specialist.score(person))
            candidate = bool(
                score >= float(self.confusion_specialist.threshold)
                and str(person.get("feedback_3class", "")) != "low_re_engage"
                and _confusion_screen_facing_evidence(person, self.live_policy)
                and _personal_confusion_expression_change(person, self.live_policy)
                and not _strong_posture_drift_evidence(person, self.live_policy)
            )
            person.update(
                {
                    "signalroom_confusion_specialist_model": self.confusion_specialist.model_id,
                    "signalroom_confusion_specialist_score": round(score, 8),
                    "signalroom_confusion_specialist_threshold": round(
                        float(self.confusion_specialist.threshold),
                        8,
                    ),
                    "signalroom_confusion_specialist_candidate": candidate,
                }
            )
            output.append(person)
        return output

    def _apply_sustained_confusion(
        self,
        session_id: str,
        people: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        """Promote subtle confusion only when several independent cues persist."""

        if self.live_policy.confusion_specialist_enabled:
            return self._apply_sustained_specialist_confusion(session_id, people)

        streaks = self._confusion_streaks.setdefault(session_id, {})
        exit_streaks = self._confusion_exit_streaks.setdefault(session_id, {})
        fallback_streaks = self._confusion_fallback_streaks.setdefault(session_id, {})
        confirmed = self._confirmed_confusion.setdefault(session_id, set())
        output: list[dict[str, object]] = []
        current_keys: set[str] = set()
        for row in people:
            person = dict(row)
            key = str(person.get("participant_key", ""))
            if not key:
                output.append(person)
                continue
            current_keys.add(key)
            is_fallback = str(person.get("detector_source", "")).startswith("opencv_")
            fallback_streaks[key] = fallback_streaks.get(key, 0) + 1 if is_fallback else 0
            fallback_continuation_allowed = bool(
                not is_fallback
                or fallback_streaks[key] <= self.live_policy.confusion_fallback_max_consecutive
            )
            raw_confused = bool(
                str(person.get("feedback_3class", "")) == "confused"
                and str(person.get("policy_status", "")) != "no_strong_signal"
                and _credible_confusion_probability(person, self.live_policy)
                and _personal_confusion_expression_change(person, self.live_policy)
                and _confusion_screen_facing_evidence(person, self.live_policy)
                and not _latest_relaxed_following_evidence(person, self.live_policy)
                and not _strong_posture_drift_evidence(person, self.live_policy)
            )
            entry_candidate = raw_confused or _subtle_confusion_candidate(person, self.live_policy)
            if not fallback_continuation_allowed:
                entry_candidate = False
            was_confirmed = key in confirmed
            if (
                not was_confirmed
                and streaks.get(key, 0) > 0
                and fallback_continuation_allowed
                and _confirmed_confusion_continues(person, self.live_policy)
            ):
                entry_candidate = True
            continuation_candidate = bool(
                was_confirmed
                and fallback_continuation_allowed
                and _confirmed_confusion_continues(person, self.live_policy)
            )
            if was_confirmed and _strong_drift_releases_confusion(person, self.live_policy):
                confirmed.discard(key)
                streaks[key] = 0
                exit_streaks[key] = 0
                person = _as_drift_feedback(
                    person,
                    "released_confusion_to_drift",
                    "strong low-attention evidence replaced the previous confusion state",
                )
            elif was_confirmed and _clear_following_releases_confusion(person, self.live_policy):
                confirmed.discard(key)
                streaks[key] = 0
                exit_streaks[key] = 0
                buffered_confusion = str(person.get("feedback_3class", "")) == "confused"
                person = _as_following_feedback(
                    person,
                    (
                        "released_confusion_to_current_following"
                        if buffered_confusion
                        else "released_confusion_to_following"
                    ),
                    (
                        "current relaxed following evidence clearly replaced buffered confusion"
                        if buffered_confusion
                        else "current relaxed following evidence clearly replaced confusion"
                    ),
                )
            elif was_confirmed and (entry_candidate or continuation_candidate):
                exit_streaks[key] = 0
                streaks[key] = max(streaks.get(key, 0), self.live_policy.confusion_min_consecutive)
                decision = (
                    "confirmed_sustained_confusion"
                    if entry_candidate
                    else "continued_confirmed_confusion"
                )
                reason = (
                    "current confusion evidence remains corroborated"
                    if entry_candidate
                    else "the confirmed expression persisted after motion settled"
                )
                person = _as_confusion_feedback(person, self.live_policy, decision, reason)
            elif was_confirmed:
                exit_streaks[key] = exit_streaks.get(key, 0) + 1
                if exit_streaks[key] < self.live_policy.confusion_exit_min_consecutive:
                    person = _as_confusion_feedback(
                        person,
                        self.live_policy,
                        "held_confirmed_confusion",
                        "one ambiguous contrary sample did not release confusion",
                    )
                else:
                    confirmed.discard(key)
                    streaks[key] = 0
                    exit_streaks[key] = 0
                    person.update(
                        {
                            "signalroom_decision": "released_confirmed_confusion",
                            "signalroom_reason": "two contrary samples replaced the previous confusion state",
                        }
                    )
            else:
                exit_streaks[key] = 0
                streaks[key] = streaks.get(key, 0) + 1 if entry_candidate else 0
                if streaks[key] >= self.live_policy.confusion_min_consecutive:
                    confirmed.add(key)
                    person = _as_confusion_feedback(
                        person,
                        self.live_policy,
                        "promoted_sustained_confusion",
                        "two-sample probability, expression, and pose corroboration",
                    )
            if (
                key not in confirmed
                and str(person.get("feedback_3class", "")) == "confused"
                and _person_flag(person, "signalroom_personal_baseline_ready")
                and not _personal_confusion_expression_change(person, self.live_policy)
            ):
                streaks[key] = 0
                person = _as_following_feedback(
                    person,
                    "suppressed_uncorroborated_confusion",
                    "the person-specific neutral expression overruled an uncorroborated confusion label",
                )
            elif (
                key not in confirmed
                and str(person.get("feedback_3class", "")) == "confused"
                and _latest_relaxed_following_evidence(person, self.live_policy)
            ):
                person = _as_following_feedback(
                    person,
                    "suppressed_stale_buffered_confusion",
                    "the current upright relaxed face overruled confusion remaining in the frame buffer",
                )
            person["signalroom_confusion_streak"] = streaks[key]
            person["signalroom_confusion_exit_streak"] = exit_streaks[key]
            person["signalroom_confusion_fallback_streak"] = fallback_streaks[key]
            output.append(person)
        for key in list(streaks):
            if key not in current_keys:
                streaks[key] = 0
                fallback_streaks[key] = 0
                if key in confirmed:
                    exit_streaks[key] = exit_streaks.get(key, 0) + 1
                    if exit_streaks[key] >= self.live_policy.confusion_exit_min_consecutive:
                        confirmed.discard(key)
                        exit_streaks[key] = 0
        return output

    def _apply_sustained_specialist_confusion(
        self,
        session_id: str,
        people: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        """Use the specialist as the authoritative confusion gate with hysteresis."""

        streaks = self._confusion_streaks.setdefault(session_id, {})
        exit_streaks = self._confusion_exit_streaks.setdefault(session_id, {})
        confirmed = self._confirmed_confusion.setdefault(session_id, set())
        output: list[dict[str, object]] = []
        current_keys: set[str] = set()
        for row in people:
            person = dict(row)
            key = str(person.get("participant_key", ""))
            if not key:
                output.append(person)
                continue
            current_keys.add(key)
            candidate = _person_flag(
                person,
                "signalroom_confusion_specialist_candidate",
            )
            was_confirmed = key in confirmed
            explicit_drift = str(person.get("feedback_3class", "")) == "low_re_engage"
            if explicit_drift:
                confirmed.discard(key)
                streaks[key] = 0
                exit_streaks[key] = 0
                if was_confirmed:
                    person = _as_drift_feedback(
                        person,
                        "released_specialist_confusion_to_drift",
                        "the upstream drift state has priority over specialist confusion",
                    )
            elif was_confirmed and _strong_drift_releases_confusion(
                person,
                self.live_policy,
            ):
                confirmed.discard(key)
                streaks[key] = 0
                exit_streaks[key] = 0
                person = _as_drift_feedback(
                    person,
                    "released_specialist_confusion_to_drift",
                    "strong posture evidence replaced specialist confusion",
                )
            elif candidate:
                streaks[key] = streaks.get(key, 0) + 1
                exit_streaks[key] = 0
                if streaks[key] >= self.live_policy.confusion_min_consecutive:
                    confirmed.add(key)
                    person = _as_confusion_feedback(
                        person,
                        self.live_policy,
                        (
                            "continued_specialist_confusion"
                            if was_confirmed
                            else "promoted_specialist_confusion"
                        ),
                        "two specialist-positive screen-facing samples persisted",
                    )
            elif was_confirmed:
                streaks[key] = max(
                    streaks.get(key, 0),
                    self.live_policy.confusion_min_consecutive,
                )
                exit_streaks[key] = exit_streaks.get(key, 0) + 1
                if exit_streaks[key] < self.live_policy.confusion_exit_min_consecutive:
                    person = _as_confusion_feedback(
                        person,
                        self.live_policy,
                        "held_specialist_confusion",
                        "one specialist-negative sample did not release confusion",
                    )
                else:
                    confirmed.discard(key)
                    streaks[key] = 0
                    exit_streaks[key] = 0
                    if str(person.get("feedback_3class", "")) == "confused":
                        person = _as_following_feedback(
                            person,
                            "released_specialist_confusion",
                            "two specialist-negative samples restored following",
                        )
            else:
                streaks[key] = 0
                exit_streaks[key] = 0
                if str(person.get("feedback_3class", "")) == "confused":
                    person = _as_following_feedback(
                        person,
                        "specialist_rejected_confusion",
                        "the orientation-aware specialist did not corroborate confusion",
                    )
            person["signalroom_confusion_streak"] = streaks[key]
            person["signalroom_confusion_exit_streak"] = exit_streaks[key]
            person["signalroom_confusion_fallback_streak"] = 0
            output.append(person)
        for key in list(streaks):
            if key in current_keys:
                continue
            streaks[key] = 0
            if key in confirmed:
                exit_streaks[key] = exit_streaks.get(key, 0) + 1
                if exit_streaks[key] >= self.live_policy.confusion_exit_min_consecutive:
                    confirmed.discard(key)
                    exit_streaks[key] = 0
        return output

    def _apply_sustained_drift(
        self,
        session_id: str,
        people: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        """Recover strong drift evidence that the engaged-first guard suppressed."""

        streaks = self._drift_streaks.setdefault(session_id, {})
        profile_holds = self._profile_drift_holds.setdefault(session_id, {})
        blank_streaks = self._blank_stare_streaks.setdefault(session_id, {})
        blank_exit_streaks = self._blank_stare_exit_streaks.setdefault(session_id, {})
        confirmed_blank_stares = self._confirmed_blank_stares.setdefault(session_id, set())
        output: list[dict[str, object]] = []
        current_keys: set[str] = set()
        for row in people:
            person = dict(row)
            key = str(person.get("participant_key", ""))
            if not key:
                output.append(person)
                continue
            current_keys.add(key)
            blank_entry = _sustained_frontal_blank_stare_evidence(person, self.live_policy)
            blank_was_confirmed = key in confirmed_blank_stares
            if blank_entry:
                blank_streaks[key] = blank_streaks.get(key, 0) + 1
                blank_exit_streaks[key] = 0
                if blank_streaks[key] >= self.live_policy.blank_stare_min_consecutive:
                    confirmed_blank_stares.add(key)
            elif blank_was_confirmed:
                blank_streaks[key] = max(
                    blank_streaks.get(key, 0),
                    self.live_policy.blank_stare_min_consecutive,
                )
                if _clear_frontal_blank_stare_evidence(person, self.live_policy):
                    blank_exit_streaks[key] = blank_exit_streaks.get(key, 0) + 1
                    if (
                        blank_exit_streaks[key]
                        >= self.live_policy.blank_stare_exit_min_consecutive
                    ):
                        confirmed_blank_stares.discard(key)
                        blank_streaks[key] = 0
                        blank_exit_streaks[key] = 0
                else:
                    blank_exit_streaks[key] = 0
            else:
                blank_streaks[key] = 0
                blank_exit_streaks[key] = 0
            blank_confirmed = key in confirmed_blank_stares
            profile_entry = _profile_side_turn_evidence(person, self.live_policy)
            gallery_posture_entry = _gallery_posture_drift_entry_evidence(
                person,
                self.live_policy,
            )
            profile_continuation = bool(
                profile_holds.get(key, 0) > 0
                and (
                    _crop_profile_drift_continuation_evidence(person, self.live_policy)
                    or _gallery_posture_drift_continuation_evidence(
                        person,
                        self.live_policy,
                    )
                )
            )
            candidate = bool(
                _strong_drift_evidence(person, self.live_policy)
                or profile_continuation
                or blank_confirmed
            )
            if gallery_posture_entry:
                profile_holds[key] = self.live_policy.gallery_posture_handoff_hold_samples
            elif profile_entry:
                profile_holds[key] = self.live_policy.small_gallery_profile_drift_hold_samples
            elif profile_continuation:
                profile_holds[key] = max(profile_holds.get(key, 0) - 1, 0)
            else:
                profile_holds[key] = 0
            if candidate:
                streaks[key] = streaks.get(key, 0) + 1
                if (
                    blank_confirmed
                    or _immediate_posture_drift_evidence(person, self.live_policy)
                ):
                    streaks[key] = max(
                        streaks[key],
                        self.live_policy.drift_recovery_min_consecutive,
                    )
            else:
                streaks[key] = 0
            person["signalroom_drift_streak"] = streaks[key]
            person["signalroom_profile_drift_hold"] = profile_holds[key]
            person["signalroom_blank_stare_streak"] = blank_streaks[key]
            person["signalroom_blank_stare_exit_streak"] = blank_exit_streaks[key]
            person["signalroom_blank_stare_confirmed"] = blank_confirmed
            if (
                candidate
                and streaks[key] >= self.live_policy.drift_recovery_min_consecutive
                and (
                    str(person.get("feedback_3class", "")) in {"engaged", "highly_engaged"}
                    or (
                        str(person.get("feedback_3class", "")) == "confused"
                        and (
                            _strong_posture_drift_evidence(person, self.live_policy)
                            or profile_continuation
                        )
                    )
                )
            ):
                self._confirmed_confusion.setdefault(session_id, set()).discard(key)
                self._confusion_streaks.setdefault(session_id, {})[key] = 0
                self._confusion_exit_streaks.setdefault(session_id, {})[key] = 0
                person = _as_drift_feedback(
                    person,
                    (
                        "promoted_sustained_blank_stare"
                        if blank_confirmed
                        and not _strong_posture_drift_evidence(person, self.live_policy)
                        and not profile_continuation
                        else "promoted_sustained_drift"
                    ),
                    (
                        "six static screen-facing samples showed low-dominant blank-stare evidence"
                        if blank_confirmed
                        and not _strong_posture_drift_evidence(person, self.live_policy)
                        and not profile_continuation
                        else "two samples showed corroborated low-attention or deep downward-pose evidence"
                    ),
                )
                person["signalroom_drift_streak"] = streaks[key]
                person["signalroom_profile_drift_hold"] = profile_holds[key]
                person["signalroom_blank_stare_streak"] = blank_streaks[key]
                person["signalroom_blank_stare_exit_streak"] = blank_exit_streaks[key]
                person["signalroom_blank_stare_confirmed"] = blank_confirmed
            output.append(person)
        for key in list(streaks):
            if key not in current_keys:
                streaks[key] = 0
                profile_holds[key] = 0
                blank_streaks[key] = 0
                if key in confirmed_blank_stares:
                    blank_exit_streaks[key] = blank_exit_streaks.get(key, 0) + 1
                    if (
                        blank_exit_streaks[key]
                        >= self.live_policy.blank_stare_exit_min_consecutive
                    ):
                        confirmed_blank_stares.discard(key)
                        blank_exit_streaks[key] = 0
        return output

    def _apply_supported_head_concern(
        self,
        session_id: str,
        people: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        """Use hand-to-head contact only when low-attention cues corroborate it."""

        streaks = self._head_support_streaks.setdefault(session_id, {})
        output: list[dict[str, object]] = []
        current_keys: set[str] = set()
        for row in people:
            person = dict(row)
            key = str(person.get("participant_key", ""))
            if not key:
                output.append(person)
                continue
            current_keys.add(key)
            if _supported_head_concern_candidate(person, self.live_policy):
                streaks[key] = streaks.get(key, 0) + 1
            else:
                streaks[key] = 0
            person["signalroom_head_support_streak"] = streaks[key]
            if (
                streaks[key] >= self.live_policy.head_support_min_consecutive
                and str(person.get("feedback_3class", "")) in {"engaged", "highly_engaged"}
            ):
                low_probability = _person_value(person, "calibrator_prob_low_re_engage")
                message = "Sustained head-down attention cues are visible. Bring this participant back in."
                person.update(
                    {
                        "pre_signalroom_feedback_3class": str(person.get("feedback_3class", "")),
                        "pre_signalroom_policy_status": str(person.get("policy_status", "")),
                        "feedback_3class": "low_re_engage",
                        "feedback_binary": "re_engage",
                        "feedback_action": "re_engage",
                        "policy_status": "show_feedback",
                        "policy_message": message,
                        "presenter_message": message,
                        "confidence": round(max(0.55, low_probability), 8),
                        "signalroom_decision": "promoted_supported_head_concern",
                        "signalroom_reason": "hand-to-head contact persisted with head-down or low-attention evidence",
                    }
                )
            output.append(person)
        for key in list(streaks):
            if key not in current_keys:
                streaks[key] = 0
        return output

    def _apply_sustained_high_engagement(
        self,
        session_id: str,
        people: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        """Promote highly engaged only when positive checkpoint cues persist."""

        streaks = self._high_engagement_streaks.setdefault(session_id, {})
        output: list[dict[str, object]] = []
        current_keys: set[str] = set()
        for row in people:
            person = dict(row)
            key = str(person.get("participant_key", ""))
            if not key:
                output.append(person)
                continue
            current_keys.add(key)
            if _high_engagement_candidate(person, self.live_policy):
                streaks[key] = streaks.get(key, 0) + 1
            else:
                streaks[key] = 0
            person["signalroom_high_engagement_streak"] = streaks[key]
            if streaks[key] >= self.live_policy.high_engagement_min_consecutive:
                high_probability = _person_value(person, "calibrator_prob_highly_engaged")
                raw_high_probability = _person_value(person, "prob_3")
                smile_evidence = min(0.85, 0.50 + 2.0 * _person_value(person, "heuristic_smile"))
                confidence = max(0.55, high_probability, raw_high_probability, smile_evidence)
                message = "Strong positive engagement cues persisted. Continue or go deeper."
                person.update(
                    {
                        "pre_signalroom_feedback_3class": str(person.get("feedback_3class", "")),
                        "pre_signalroom_policy_status": str(person.get("policy_status", "")),
                        "feedback_3class": "highly_engaged",
                        "feedback_binary": "continue",
                        "feedback_action": "deepen",
                        "policy_status": "show_feedback",
                        "policy_message": message,
                        "presenter_message": message,
                        "confidence": round(confidence, 8),
                        "signalroom_decision": "promoted_sustained_high_engagement",
                        "signalroom_reason": "two-sample positive probability or smile evidence",
                    }
                )
            output.append(person)
        for key in list(streaks):
            if key not in current_keys:
                streaks[key] = 0
        return output

    def _retain_recent_cues(
        self,
        session_id: str,
        people: Sequence[Mapping[str, object]],
        captured_at: float,
    ) -> list[dict[str, object]]:
        """Bridge brief detector misses without pretending a stale box is current."""

        cache = self._recent_people.setdefault(session_id, {})
        current_keys = {str(person.get("participant_key", "")) for person in people}
        output: list[dict[str, object]] = []
        for row in people:
            person = dict(row)
            key = str(person.get("participant_key", ""))
            cached = cache.get(key)
            if not _is_reliable_cue(person) and cached is not None:
                age = max(float(captured_at) - float(cached.get("captured_at", 0.0) or 0.0), 0.0)
                if (
                    age <= self.live_policy.recent_cue_hold_seconds
                    and not _current_cue_contradicts_recent(
                        person,
                        cached,
                        self.live_policy,
                    )
                ):
                    person = _merge_recent_state(person, cached, age)
            output.append(person)
            if (
                key
                and _is_reliable_cue(person)
                and str(person.get("signalroom_decision", "")) != "retained_recent_reliable_cue"
            ):
                cache[key] = {"captured_at": float(captured_at), "person": dict(person)}

        for key, cached in list(cache.items()):
            age = max(float(captured_at) - float(cached.get("captured_at", 0.0) or 0.0), 0.0)
            if age > self.live_policy.recent_cue_hold_seconds:
                cache.pop(key, None)
                continue
            if key in current_keys:
                continue
            cached_person = cached.get("person")
            if not isinstance(cached_person, Mapping):
                continue
            output.append(_recent_cue_person(cached_person, age, self.live_policy.recent_cue_hold_seconds))
        return sorted(output, key=lambda person: _person_value(person, "bbox_left"))

    def finish_session(self, session_id: str) -> dict[str, object]:
        state = self.read_session(session_id)
        settings = SignalRoomSettings.from_mapping(_mapping(state.get("settings")))
        samples = self._read_samples(session_id)
        room_samples = [dict(sample.get("room", {})) for sample in samples]
        peak_visible_people = max(
            (int(sample.get("current_visible_people", 0) or 0) for sample in room_samples),
            default=0,
        )
        summary_denominator = (
            settings.expected_participants
            if settings.participant_count_mode == "fixed"
            else max(peak_visible_people, 1)
        )
        summary = summarize_signalroom_samples(room_samples, summary_denominator)
        summary["participant_count_mode"] = settings.participant_count_mode
        summary["peak_visible_people"] = peak_visible_people
        report = {
            "session_id": session_id,
            "product": ATTENTRIX_PRODUCT_NAME,
            "model_version": SIGNALROOM_MODEL_VERSION,
            "compute_profile": state.get(
                "compute_profile",
                SIGNALROOM_COMPUTE_PROFILE,
            ),
            "status": "finished",
            "created_at": state.get("created_at", ""),
            "finished_at": _utc_now(),
            "settings": asdict(settings),
            "privacy": state.get("privacy", {}),
            "recording": state.get("recording"),
            "summary": summary,
            "timeline": room_samples,
        }
        session_dir = self._session_dir(session_id)
        (session_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        self._write_participant_csv(session_dir / "participant_timeline.csv", samples)
        next_state = {
            **state,
            "status": "finished",
            "finished_at": report["finished_at"],
            "summary": summary,
        }
        self._write_state(session_id, next_state)
        release = getattr(self.engine, "release", None)
        if callable(release):
            release(session_id)
        self._recent_people.pop(session_id, None)
        self._confusion_streaks.pop(session_id, None)
        self._confusion_exit_streaks.pop(session_id, None)
        self._confusion_fallback_streaks.pop(session_id, None)
        self._confirmed_confusion.pop(session_id, None)
        self._drift_streaks.pop(session_id, None)
        self._profile_drift_holds.pop(session_id, None)
        self._blank_stare_streaks.pop(session_id, None)
        self._blank_stare_exit_streaks.pop(session_id, None)
        self._confirmed_blank_stares.pop(session_id, None)
        self._detector_capacities.pop(session_id, None)
        self._head_support_streaks.pop(session_id, None)
        self._high_engagement_streaks.pop(session_id, None)
        self._personal_baselines.pop(session_id, None)
        return report

    def artifact_path(self, session_id: str, artifact: str) -> Path:
        allowed = {
            "summary.json",
            "participant_timeline.csv",
            "semantic_events.jsonl",
            "semantic_transport_summary.json",
        }
        if artifact not in allowed:
            raise FileNotFoundError("Unknown Attentrix artifact.")
        path = self._session_dir(session_id) / artifact
        if not path.exists():
            raise FileNotFoundError(f"Attentrix artifact is not ready: {artifact}")
        return path

    def _session_dir(self, session_id: str, must_exist: bool = True) -> Path:
        if not SESSION_ID_PATTERN.fullmatch(str(session_id)):
            raise ValueError("Invalid session id.")
        path = (self.root / str(session_id)).resolve()
        root = self.root.resolve()
        if path.parent != root:
            raise ValueError("Invalid session id.")
        if must_exist and not path.exists():
            raise FileNotFoundError("Unknown Attentrix session.")
        return path

    def _write_state(self, session_id: str, state: Mapping[str, object]) -> None:
        path = self._session_dir(session_id) / "signalroom.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(state), indent=2), encoding="utf-8")
        replace_with_retry(temporary, path)

    @staticmethod
    def _append_jsonl(path: Path, value: Mapping[str, object]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(value), separators=(",", ":")) + "\n")

    def _read_samples(self, session_id: str) -> list[dict[str, object]]:
        path = self._session_dir(session_id) / "samples.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    @staticmethod
    def _write_participant_csv(path: Path, samples: Sequence[Mapping[str, object]]) -> None:
        fields = [
            "sample_index",
            "captured_at",
            "page_index",
            "participant_key",
            "feedback_3class",
            "confidence",
            "policy_status",
            "visible_now",
            "tracking_status",
            "cue_age_seconds",
            "detector_source",
            "bbox_left",
            "bbox_top",
            "bbox_right",
            "bbox_bottom",
        ]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for sample in samples:
                for person in sample.get("people", []):
                    if not isinstance(person, Mapping):
                        continue
                    writer.writerow(
                        {
                            "sample_index": sample.get("sample_index", ""),
                            "captured_at": sample.get("captured_at", ""),
                            "page_index": sample.get("page_index", ""),
                            **{field: person.get(field, "") for field in fields[3:]},
                        }
                    )


def aggregate_signalroom_snapshot(
    people: Sequence[Mapping[str, object]],
    expected_participants: int,
    captured_at: float,
    page_index: int,
) -> dict[str, object]:
    """Create one glanceable room state from measurable individual cues."""

    measurable = [
        dict(person)
        for person in people
        if str(person.get("feedback_3class", "")) in ALLOWED_STATES
        and str(person.get("policy_status", "")) != "no_strong_signal"
    ]
    counts = {state: sum(str(person.get("feedback_3class")) == state for person in measurable) for state in ALLOWED_STATES}
    count = len(measurable)
    current_visible_count = sum(bool(person.get("visible_now", True)) for person in measurable)
    recent_cue_count = sum(
        not bool(person.get("visible_now", True)) and str(person.get("tracking_status", "")) == "recent_cue"
        for person in measurable
    )
    denominator = max(count, 1)
    following_count = counts["engaged"] + counts["highly_engaged"]
    coverage = min(current_visible_count / max(int(expected_participants), 1), 1.0)
    following_rate = following_count / denominator if count else 0.0
    highly_engaged_rate = counts["highly_engaged"] / denominator if count else 0.0
    engaged_rate = counts["engaged"] / denominator if count else 0.0
    confusion_rate = counts["confused"] / denominator if count else 0.0
    drift_rate = counts["low_re_engage"] / denominator if count else 0.0
    confidence = fmean(float(person.get("confidence", 0.0) or 0.0) for person in measurable) if measurable else 0.0
    action, title, message, signal_status = _room_action(count, following_rate, confusion_rate, drift_rate)
    if count and current_visible_count == 0 and recent_cue_count:
        action, title, message, signal_status = _recent_room_action(action)
    return {
        "captured_at": round(float(captured_at), 3),
        "page_index": int(page_index),
        "expected_participants": int(expected_participants),
        "measurable_people": count,
        "current_visible_people": current_visible_count,
        "recent_cue_people": recent_cue_count,
        "coverage_rate": round(coverage, 6),
        "following_count": following_count,
        "following_rate": round(following_rate, 6),
        "highly_engaged_count": counts["highly_engaged"],
        "highly_engaged_rate": round(highly_engaged_rate, 6),
        "engaged_count": counts["engaged"],
        "engaged_rate": round(engaged_rate, 6),
        "confused_count": counts["confused"],
        "confusion_rate": round(confusion_rate, 6),
        "attention_drift_count": counts["low_re_engage"],
        "attention_drift_rate": round(drift_rate, 6),
        "average_confidence": round(confidence, 6),
        "action": action,
        "title": title,
        "message": message,
        "signal_status": signal_status,
    }


def _project_review_sample(sample: Mapping[str, object]) -> dict[str, object]:
    """Project one persisted sample into the fields required by replay UI."""

    person_fields = (
        "audience_member_id",
        "feedback_3class",
        "feedback_action",
        "presenter_message",
        "confidence",
        "policy_status",
        "visible_now",
        "tracking_status",
        "cue_age_seconds",
        "bbox_left",
        "bbox_top",
        "bbox_right",
        "bbox_bottom",
    )
    room_fields = (
        "expected_participants",
        "measurable_people",
        "current_visible_people",
        "recent_cue_people",
        "coverage_rate",
        "following_count",
        "following_rate",
        "highly_engaged_count",
        "highly_engaged_rate",
        "engaged_count",
        "engaged_rate",
        "confused_count",
        "confusion_rate",
        "attention_drift_count",
        "attention_drift_rate",
        "average_confidence",
        "action",
        "title",
        "message",
        "signal_status",
    )
    people_value = sample.get("people")
    people = people_value if isinstance(people_value, Sequence) else ()
    room = _mapping(sample.get("room"))
    return {
        "sample_index": int(sample.get("sample_index", 0) or 0),
        "captured_at": round(float(sample.get("captured_at", 0.0) or 0.0), 3),
        "page_index": int(sample.get("page_index", 1) or 1),
        "people": [
            {
                key: person[key]
                for key in person_fields
                if key in person
            }
            for person in people
            if isinstance(person, Mapping)
        ],
        "room": {
            key: room[key]
            for key in room_fields
            if key in room
        },
    }


def summarize_signalroom_samples(
    samples: Sequence[Mapping[str, object]],
    expected_participants: int,
) -> dict[str, object]:
    """Summarize room samples without reinterpreting individual states."""

    if not samples:
        return {
            "sample_count": 0,
            "valid_sample_count": 0,
            "observation_rate": 0.0,
            "duration_seconds": 0.0,
            "expected_participants": int(expected_participants),
            "average_measurable_people": 0.0,
            "average_current_visible_people": 0.0,
            "average_recent_cue_people": 0.0,
            "average_coverage_rate": 0.0,
            "average_following_rate": 0.0,
            "average_highly_engaged_rate": 0.0,
            "average_engaged_rate": 0.0,
            "average_confusion_rate": 0.0,
            "average_attention_drift_rate": 0.0,
            "peak_confusion_rate": 0.0,
            "peak_attention_drift_rate": 0.0,
            "dominant_action": "observe",
        }
    values = [dict(sample) for sample in samples]
    valid_values = [item for item in values if _sample_has_visible_cue(item)]
    captured = [float(sample.get("captured_at", 0.0) or 0.0) for sample in values]
    actions = [str(sample.get("action", "observe")) for sample in valid_values]
    action_counts = {action: actions.count(action) for action in set(actions)}
    dominant_action = max(action_counts, key=lambda action: (action_counts[action], action)) if action_counts else "observe"

    def valid_average(key: str, fallback_key: str | None = None) -> float:
        if not valid_values:
            return 0.0
        return fmean(
            float(item.get(key, item.get(fallback_key, 0.0) if fallback_key else 0.0) or 0.0)
            for item in valid_values
        )

    def valid_peak(key: str) -> float:
        return max((float(item.get(key, 0.0) or 0.0) for item in valid_values), default=0.0)

    return {
        "sample_count": len(values),
        "valid_sample_count": len(valid_values),
        "observation_rate": round(len(valid_values) / len(values), 6),
        "duration_seconds": round(max(captured) - min(captured), 3),
        "expected_participants": int(expected_participants),
        "average_measurable_people": round(fmean(float(item.get("measurable_people", 0.0) or 0.0) for item in values), 3),
        "average_current_visible_people": round(
            fmean(float(item.get("current_visible_people", item.get("measurable_people", 0.0)) or 0.0) for item in values),
            3,
        ),
        "average_recent_cue_people": round(
            fmean(float(item.get("recent_cue_people", 0.0) or 0.0) for item in values),
            3,
        ),
        "average_coverage_rate": round(fmean(float(item.get("coverage_rate", 0.0) or 0.0) for item in values), 6),
        "average_following_rate": round(valid_average("following_rate"), 6),
        "average_highly_engaged_rate": round(valid_average("highly_engaged_rate"), 6),
        "average_engaged_rate": round(valid_average("engaged_rate", "following_rate"), 6),
        "average_confusion_rate": round(valid_average("confusion_rate"), 6),
        "average_attention_drift_rate": round(valid_average("attention_drift_rate"), 6),
        "peak_confusion_rate": round(valid_peak("confusion_rate"), 6),
        "peak_attention_drift_rate": round(valid_peak("attention_drift_rate"), 6),
        "dominant_action": dominant_action,
    }


def _room_action(measurable_people: int, following: float, confusion: float, drift: float) -> tuple[str, str, str, str]:
    if measurable_people <= 0:
        return ("observe", "Waiting for a visible cue", "Keep the Zoom gallery visible while Attentrix looks again.", "waiting")
    if confusion >= 0.25 and confusion >= drift:
        if measurable_people == 1:
            return ("clarify", "A visible cue suggests confusion", "Check understanding before changing the pace.", "ready")
        return ("clarify", "Check understanding", "Pause briefly and clarify the current point.", "ready")
    if drift >= 0.25:
        if measurable_people == 1:
            return ("re_engage", "A visible cue suggests drift", "Invite a response, then check the room again.", "ready")
        return ("re_engage", "Bring the room back", "Invite a response or change the pace.", "ready")
    if following >= 0.75:
        if measurable_people == 1:
            return ("continue", "The visible cue is following", "Continue, then check the wider room again.", "ready")
        return ("continue", "The room is with you", "Continue at the current pace.", "ready")
    return ("monitor", "Keep an eye on the room", "Continue, then check the room again shortly.", "ready")


def _recent_room_action(action: str) -> tuple[str, str, str, str]:
    copy = {
        "clarify": (
            "clarify",
            "The last visible cue suggested confusion",
            "Attentrix is reacquiring the face. Check understanding if the cue continues.",
            "recent",
        ),
        "re_engage": (
            "re_engage",
            "The last visible cue suggested drift",
            "Attentrix is reacquiring the face. Re-engage if the cue continues.",
            "recent",
        ),
        "continue": (
            "continue",
            "The last visible cue was following",
            "Attentrix is reacquiring the face while briefly holding the last reliable cue.",
            "recent",
        ),
        "monitor": (
            "monitor",
            "Reacquiring the visible cue",
            "The last reliable cue is held briefly while the face returns.",
            "recent",
        ),
    }
    return copy.get(action, copy["monitor"])


def _subtle_confusion_candidate(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    state = str(person.get("feedback_3class", ""))
    status = str(person.get("policy_status", ""))
    if state == "confused":
        return False
    if not _confusion_screen_facing_evidence(person, policy):
        return False
    if _strong_posture_drift_evidence(person, policy):
        return False
    if _latest_relaxed_following_evidence(person, policy):
        return False
    if not _personal_confusion_expression_change(person, policy):
        return False
    confusion = _person_value(person, "calibrator_prob_confused")
    low = _person_value(person, "calibrator_prob_low_re_engage")
    if not _credible_confusion_probability(person, policy):
        return False
    supported_confusion = bool(
        _person_value(person, "heuristic_head_support") >= policy.supported_confusion_hand_min
        and confusion >= policy.supported_confusion_probability_min
        and confusion >= low - policy.confusion_probability_low_margin
        and _person_value(person, "heuristic_eye_squint") >= policy.supported_confusion_eye_squint_min
        and max(
            _person_value(person, "heuristic_brow_down"),
            _person_value(person, "heuristic_frown"),
            _person_value(person, "heuristic_eye_closed"),
        )
        >= policy.supported_confusion_expression_min
    )
    frontal_squint = bool(
        confusion >= policy.frontal_confusion_probability_min
        and confusion >= low + policy.frontal_confusion_probability_margin
        and _person_value(person, "heuristic_eye_squint") >= policy.frontal_confusion_eye_squint_min
        and _person_value(person, "heuristic_eye_closed") >= policy.frontal_confusion_eye_closed_min
        and _person_value(person, "heuristic_eye_closed") <= policy.frontal_confusion_eye_closed_max
        and _person_value(person, "heuristic_pose_motion") >= policy.frontal_confusion_pose_motion_min
        and abs(_person_value(person, "heuristic_head_pitch")) <= policy.frontal_confusion_head_pitch_max
        and abs(_person_value(person, "heuristic_head_yaw")) <= policy.frontal_confusion_head_yaw_max
    )
    tilted_confusion = bool(
        confusion >= policy.tilted_confusion_probability_min
        and confusion >= low - policy.tilted_confusion_probability_low_margin
        and _person_value(person, "prob_2") + _person_value(person, "prob_3")
        >= policy.tilted_confusion_visual_engaged_min
        and _person_value(person, "heuristic_eye_squint") >= policy.tilted_confusion_eye_squint_min
        and _person_value(person, "heuristic_pose_motion") >= policy.tilted_confusion_pose_motion_min
        and abs(_person_value(person, "heuristic_head_tilt")) >= policy.tilted_confusion_head_tilt_min
        and abs(_person_value(person, "heuristic_head_pitch")) <= policy.tilted_confusion_head_pitch_max
        and abs(_person_value(person, "heuristic_head_yaw")) <= policy.tilted_confusion_head_yaw_max
    )
    static_tilt_confusion = bool(
        _person_value(person, "prob_2") + _person_value(person, "prob_3")
        >= policy.static_tilt_confusion_visual_engaged_min
        and _person_value(person, "heuristic_eye_squint")
        >= policy.static_tilt_confusion_eye_squint_min
        and _person_value(person, "heuristic_brow_down")
        >= policy.static_tilt_confusion_brow_down_min
        and _person_value(person, "heuristic_smile")
        <= policy.static_tilt_confusion_smile_max
        and abs(_person_value(person, "heuristic_head_tilt"))
        >= policy.static_tilt_confusion_head_tilt_min
        and abs(_person_value(person, "heuristic_head_pitch"))
        <= policy.static_tilt_confusion_head_pitch_max
        and abs(_person_value(person, "heuristic_head_yaw"))
        <= policy.static_tilt_confusion_head_yaw_max
        and _person_value(person, "heuristic_forwardness")
        >= policy.static_tilt_confusion_forwardness_min
        and _person_value(person, "heuristic_forwardness")
        <= policy.static_tilt_confusion_forwardness_max
    )
    if status == "show_feedback" and state == "low_re_engage" and not (
        frontal_squint or tilted_confusion or static_tilt_confusion or supported_confusion
    ):
        return False
    bounded_pose = bool(
        confusion >= policy.confusion_probability_min
        and confusion >= low - policy.confusion_probability_low_margin
        and _person_value(person, "heuristic_eye_squint") >= policy.confusion_eye_squint_min
        and _person_value(person, "heuristic_pose_motion") >= policy.confusion_pose_motion_min
        and abs(_person_value(person, "heuristic_head_tilt")) >= policy.confusion_head_tilt_min
        and _person_value(person, "heuristic_forwardness") >= policy.confusion_forwardness_min
        and _person_value(person, "heuristic_forwardness") <= policy.confusion_forwardness_max
    )
    relative_expression_confusion = bool(
        policy.personal_relative_confusion_enabled
        and _personal_relative_confusion_evidence(person, policy)
    )
    return bool(
        frontal_squint
        or tilted_confusion
        or static_tilt_confusion
        or supported_confusion
        or bounded_pose
        or relative_expression_confusion
        or _latest_confusion_entry_evidence(person, policy)
    )


def _latest_confusion_posture_persists(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Use the current frame to distinguish a held confused pose from its transition."""

    if (
        not _person_flag(person, "latest_observation_current")
        or not _person_flag(person, "latest_expression_available")
        or not _confusion_screen_facing_evidence(person, policy)
        or _strong_posture_drift_evidence(person, policy)
    ):
        return False
    expression_persists = bool(
        _person_value(person, "latest_eye_squint")
        >= policy.latest_confusion_eye_squint_min
        and (
            _person_value(person, "latest_eye_closed")
            >= policy.latest_confusion_eye_closed_min
            or _person_value(person, "latest_brow_down")
            >= policy.latest_confusion_brow_down_min
            or _person_value(person, "latest_frown")
            >= policy.latest_confusion_frown_min
        )
    )
    return bool(
        abs(_person_value(person, "latest_head_tilt_signed"))
        >= policy.latest_confusion_head_tilt_min
        and expression_persists
        and _person_value(person, "latest_smile") <= policy.latest_confusion_smile_max
    )


def _credible_confusion_probability(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Require probability evidence before a new confusion state can begin."""

    confusion = _person_value(person, "calibrator_prob_confused")
    low = _person_value(person, "calibrator_prob_low_re_engage")
    return bool(
        (
            policy.personal_relative_confusion_enabled
            and _personal_relative_confusion_evidence(person, policy)
        )
        or (
            confusion >= policy.confusion_probability_min
            and confusion >= low - policy.confusion_probability_low_margin
        )
    )


def _latest_confusion_entry_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Require calibrated confusion support before current posture can enter confusion."""

    return bool(
        _credible_confusion_probability(person, policy)
        and _latest_confusion_posture_persists(person, policy)
    )


def _latest_relaxed_following_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Return true only for a current upright, relaxed face observation."""

    if (
        not _person_flag(person, "latest_observation_current")
        or not _person_flag(person, "latest_expression_available")
    ):
        return False
    if (
        _strong_posture_drift_evidence(person, policy)
    ):
        return False
    if _person_flag(person, "pose_evidence_reliable"):
        if abs(_person_value(person, "heuristic_head_yaw")) >= policy.drift_side_yaw_min:
            return False
        if _downward_attention_evidence(person, policy):
            return False
    if (
        _person_flag(person, "signalroom_personal_baseline_ready")
        and not _personal_confusion_expression_change(person, policy)
    ):
        return True
    return bool(
        abs(_person_value(person, "latest_head_tilt_signed"))
        <= policy.latest_following_head_tilt_max
        and _person_value(person, "latest_eye_squint")
        <= policy.latest_following_eye_squint_max
        and _person_value(person, "latest_eye_closed")
        <= policy.latest_following_eye_closed_max
        and _person_value(person, "latest_brow_down")
        <= policy.latest_following_brow_down_max
        and _person_value(person, "latest_frown")
        <= policy.latest_following_frown_max
    )


def _as_confusion_feedback(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
    decision: str,
    reason: str,
) -> dict[str, object]:
    output = dict(person)
    confusion_probability = _person_value(output, "calibrator_prob_confused")
    message = "Confusion cues persisted. Check understanding before moving on."
    output.update(
        {
            "pre_signalroom_feedback_3class": str(output.get("feedback_3class", "")),
            "pre_signalroom_policy_status": str(output.get("policy_status", "")),
            "feedback_3class": "confused",
            "feedback_binary": "continue",
            "feedback_action": "clarify",
            "policy_status": "show_feedback",
            "policy_message": message,
            "presenter_message": message,
            "confidence": round(max(policy.confusion_hold_confidence_min, confusion_probability), 8),
            "signalroom_decision": decision,
            "signalroom_reason": reason,
        }
    )
    return output


def _as_following_feedback(
    person: Mapping[str, object],
    decision: str,
    reason: str,
) -> dict[str, object]:
    """Replace a stale buffered concern with the current relaxed observation."""

    output = dict(person)
    engaged_probability = _person_value(output, "calibrator_prob_engaged")
    high_probability = _person_value(output, "calibrator_prob_highly_engaged")
    visual_following = _person_value(output, "prob_2") + _person_value(output, "prob_3")
    label = (
        "highly_engaged"
        if str(output.get("feedback_3class", "")) == "highly_engaged"
        and high_probability >= engaged_probability
        else "engaged"
    )
    message = "No strong concern is visible. Continue at the current pace."
    output.update(
        {
            "pre_signalroom_feedback_3class": str(output.get("feedback_3class", "")),
            "pre_signalroom_policy_status": str(output.get("policy_status", "")),
            "feedback_3class": label,
            "feedback_binary": "continue",
            "feedback_action": "continue",
            "policy_status": "show_feedback",
            "policy_message": message,
            "presenter_message": message,
            "confidence": round(max(0.55, engaged_probability + high_probability, visual_following), 8),
            "signalroom_decision": decision,
            "signalroom_reason": reason,
        }
    )
    return output


def _confirmed_confusion_continues(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Keep a confirmed expression after the movement used to enter it settles."""

    if not _confusion_screen_facing_evidence(person, policy):
        return False
    if not _personal_confusion_expression_change(person, policy):
        return False
    confusion = _person_value(person, "calibrator_prob_confused")
    low = _person_value(person, "calibrator_prob_low_re_engage")
    squint = _person_value(person, "heuristic_eye_squint")
    eye_closed = _person_value(person, "heuristic_eye_closed")
    pose_is_bounded = bool(
        abs(_person_value(person, "heuristic_head_pitch"))
        <= policy.confusion_continuation_head_pitch_max
        and abs(_person_value(person, "heuristic_head_yaw"))
        <= policy.confusion_continuation_head_yaw_max
    )
    expression_persists = bool(
        confusion >= policy.confusion_continuation_strong_probability_min
        and confusion >= low - policy.confusion_continuation_strong_low_margin
        and squint >= policy.confusion_continuation_strong_eye_squint_min
        and eye_closed >= policy.confusion_continuation_eye_closed_min
    )
    static_tilt_persists = bool(
        confusion >= policy.confusion_continuation_probability_min
        and confusion >= low - policy.confusion_continuation_low_margin
        and squint >= policy.confusion_continuation_eye_squint_min
        and eye_closed >= policy.confusion_continuation_eye_closed_min
        and abs(_person_value(person, "heuristic_head_tilt"))
        >= policy.confusion_head_tilt_min
    )
    detector_source = str(person.get("detector_source", ""))
    fallback_probability_persists = bool(
        detector_source.startswith("opencv_")
        and confusion >= policy.confusion_fallback_continuation_probability_min
        and confusion - low >= policy.confusion_fallback_continuation_margin_min
        and eye_closed >= policy.confusion_fallback_continuation_eye_closed_min
    )
    if _strong_posture_drift_evidence(person, policy):
        return False
    relative_expression_persists = bool(
        policy.personal_relative_confusion_enabled
        and _personal_relative_confusion_evidence(person, policy)
    )
    return bool(
        _latest_confusion_posture_persists(person, policy)
        or fallback_probability_persists
        or relative_expression_persists
        or (pose_is_bounded and (expression_persists or static_tilt_persists))
    )


def _clear_following_releases_confusion(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Release immediately when relaxed following evidence clearly dominates."""

    if _latest_relaxed_following_evidence(person, policy):
        return True
    if str(person.get("feedback_3class", "")) not in {"engaged", "highly_engaged"}:
        return False
    engaged = _person_value(person, "calibrator_prob_engaged") + _person_value(
        person, "calibrator_prob_highly_engaged"
    )
    return bool(
        _person_value(person, "calibrator_prob_confused")
        <= policy.confusion_clear_following_probability_max
        and _person_value(person, "calibrator_prob_low_re_engage")
        <= policy.confusion_clear_following_low_max
        and engaged >= policy.confusion_clear_following_engaged_min
        and _person_value(person, "heuristic_eye_squint")
        <= policy.confusion_clear_following_eye_squint_max
        and _person_value(person, "heuristic_eye_closed")
        <= policy.confusion_clear_following_eye_closed_max
        and _person_value(person, "heuristic_forwardness")
        >= policy.confusion_clear_following_forwardness_min
    )


def _strong_drift_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Require low-dominant probability plus an independent behavior cue."""

    if _strong_posture_drift_evidence(person, policy):
        return True
    pose_reliable = person.get("pose_evidence_reliable", True)
    if isinstance(pose_reliable, str):
        pose_reliable = pose_reliable.strip().lower() not in {"0", "false", "no", "off"}
    if not bool(pose_reliable):
        return False
    if _downward_attention_evidence(person, policy):
        return True
    low = _person_value(person, "calibrator_prob_low_re_engage")
    confusion = _person_value(person, "calibrator_prob_confused")
    engaged = _person_value(person, "calibrator_prob_engaged") + _person_value(
        person, "calibrator_prob_highly_engaged"
    )
    if not (
        low >= policy.drift_strong_low_probability_min
        and low >= confusion + policy.drift_strong_low_margin
        and engaged <= policy.drift_strong_engaged_probability_max
    ):
        return False
    motion = _person_value(person, "heuristic_pose_motion")
    head_down = bool(
        abs(_person_value(person, "heuristic_head_pitch")) >= policy.drift_down_pitch_min
        and _person_value(person, "heuristic_eye_closed") >= policy.drift_down_eye_closed_min
    )
    still_blank = bool(
        _person_value(person, "heuristic_stability") >= policy.drift_strong_stability_min
        and motion <= policy.drift_strong_static_motion_max
    )
    direct_attention_change = bool(
        motion >= policy.drift_strong_motion_min
        or abs(_person_value(person, "heuristic_head_yaw")) >= policy.drift_side_yaw_min
        or abs(_person_value(person, "heuristic_head_tilt")) >= policy.drift_extreme_tilt_min
        or _person_value(person, "heuristic_head_support") >= policy.head_support_min
        or head_down
    )
    checkpoint_following = bool(
        str(person.get("feedback_3class", "")) in {"engaged", "highly_engaged"}
        and _person_value(person, "prob_2") + _person_value(person, "prob_3")
        >= policy.drift_visual_engaged_min
        and _person_value(person, "heuristic_forwardness")
        >= policy.drift_checkpoint_following_forwardness_min
    )
    personal_close_following = bool(
        _person_flag(person, "signalroom_personal_baseline_ready")
        and str(person.get("signalroom_personal_baseline_band", "")) == "close"
        and _person_value(person, "prob_2") + _person_value(person, "prob_3")
        >= policy.drift_visual_engaged_min
        and low < policy.personal_close_static_low_probability_min
        and _person_value(person, "signalroom_head_pitch_delta")
        < policy.personal_relative_downward_pitch_min
        and abs(_person_value(person, "heuristic_head_yaw"))
        < policy.drift_side_yaw_min
    )
    if (checkpoint_following or personal_close_following) and not direct_attention_change:
        return False
    return bool(
        direct_attention_change
        or _person_value(person, "heuristic_eye_closed") >= policy.drift_strong_eye_closed_min
        or still_blank
    )


def _sustained_frontal_blank_stare_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Identify a static frontal blank stare without weakening posture safeguards."""

    if (
        str(person.get("feedback_3class", "")) not in {"engaged", "highly_engaged"}
        or not _person_flag(person, "visible_now")
        or not _person_flag(person, "latest_observation_current")
        or not _person_flag(person, "latest_expression_available")
        or not _person_flag(person, "signalroom_personal_baseline_ready")
        or _strong_posture_drift_evidence(person, policy)
        or _downward_attention_evidence(person, policy)
    ):
        return False

    pose_available = bool(
        _person_flag(person, "pose_evidence_reliable")
        or (
            _person_flag(person, "raw_gallery_pose_available")
            and _person_value(person, "raw_gallery_pose_rate")
            >= policy.blank_stare_raw_pose_rate_min
        )
    )
    if not pose_available:
        return False

    calibrator_candidate = str(
        person.get(
            "calibrator_candidate_feedback_3class",
            person.get("calibrator_feedback_3class", ""),
        )
    )
    if calibrator_candidate != "low_re_engage":
        return False

    low = _person_value(person, "calibrator_prob_low_re_engage")
    confusion = _person_value(person, "calibrator_prob_confused")
    engaged = _person_value(person, "calibrator_prob_engaged") + _person_value(
        person, "calibrator_prob_highly_engaged"
    )
    visual_engaged = _person_value(person, "prob_2") + _person_value(person, "prob_3")
    latest_yaw = abs(
        _person_value(person, "latest_raw_head_yaw_signed")
        if "latest_raw_head_yaw_signed" in person
        else _person_value(person, "heuristic_head_yaw")
    )
    latest_pitch = abs(
        _person_value(person, "latest_raw_head_pitch_signed")
        if "latest_raw_head_pitch_signed" in person
        else _person_value(person, "heuristic_head_pitch")
    )
    passive_eyes = bool(
        _person_value(person, "heuristic_eye_squint") >= policy.blank_stare_eye_squint_min
        and _person_value(person, "heuristic_eye_closed") >= policy.blank_stare_eye_closed_min
    )
    return bool(
        low >= policy.blank_stare_low_probability_min
        and low - confusion >= policy.blank_stare_low_confusion_margin_min
        and low - engaged >= policy.blank_stare_low_engaged_margin_min
        and visual_engaged >= policy.blank_stare_visual_engaged_min
        and _person_value(person, "heuristic_forwardness") >= policy.blank_stare_forwardness_min
        and _person_value(person, "heuristic_stability") >= policy.blank_stare_stability_min
        and _person_value(person, "heuristic_pose_motion") <= policy.blank_stare_motion_max
        and latest_yaw <= policy.blank_stare_latest_yaw_max
        and latest_pitch <= policy.blank_stare_latest_pitch_max
        and abs(_person_value(person, "heuristic_head_tilt"))
        <= policy.blank_stare_head_tilt_max
        and passive_eyes
        and _person_value(person, "heuristic_smile") <= policy.blank_stare_smile_max
        and _person_value(person, "heuristic_frown") <= policy.blank_stare_frown_max
        and _person_value(person, "heuristic_brow_down") <= policy.blank_stare_brow_down_max
        and _person_value(person, "heuristic_mouth_open") <= policy.blank_stare_mouth_open_max
        and _person_value(person, "heuristic_head_support") < policy.head_support_min
    )


def _clear_frontal_blank_stare_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Require two clear attention samples before releasing a confirmed blank stare."""

    engaged = _person_value(person, "calibrator_prob_engaged") + _person_value(
        person, "calibrator_prob_highly_engaged"
    )
    low = _person_value(person, "calibrator_prob_low_re_engage")
    confusion = _person_value(person, "calibrator_prob_confused")
    positive_probability = bool(
        low <= policy.blank_stare_clear_low_probability_max
        and engaged >= policy.blank_stare_clear_engaged_probability_min
    )
    latest_yaw = abs(
        _person_value(person, "latest_raw_head_yaw_signed")
        if "latest_raw_head_yaw_signed" in person
        else _person_value(person, "heuristic_head_yaw")
    )
    latest_pitch = abs(
        _person_value(person, "latest_raw_head_pitch_signed")
        if "latest_raw_head_pitch_signed" in person
        else _person_value(person, "heuristic_head_pitch")
    )
    quiet_attention_recovery = bool(
        _person_flag(person, "visible_now")
        and _person_flag(person, "latest_observation_current")
        and _person_flag(person, "signalroom_personal_baseline_ready")
        and low <= policy.blank_stare_clear_quiet_low_probability_max
        and engaged >= policy.blank_stare_clear_quiet_engaged_probability_min
        and confusion <= policy.blank_stare_clear_quiet_confusion_probability_max
        and _person_value(person, "heuristic_forwardness")
        >= policy.blank_stare_forwardness_min
        and latest_yaw <= policy.blank_stare_latest_yaw_max
        and latest_pitch <= policy.blank_stare_latest_pitch_max
        and _person_value(person, "signalroom_eye_squint_delta")
        <= policy.blank_stare_clear_eye_squint_delta_max
        and _person_value(person, "signalroom_eye_closed_delta")
        <= policy.blank_stare_clear_eye_closed_delta_max
        and not _strong_posture_drift_evidence(person, policy)
        and not _downward_attention_evidence(person, policy)
    )
    active_positive_response = bool(
        engaged >= policy.blank_stare_clear_engaged_probability_min - 0.15
        and (
            _person_value(person, "heuristic_pose_motion")
            >= policy.blank_stare_clear_motion_min
            or _person_value(person, "heuristic_smile")
            >= policy.blank_stare_clear_smile_min
        )
    )
    return bool(
        str(person.get("feedback_3class", "")) == "confused"
        or positive_probability
        or quiet_attention_recovery
        or active_positive_response
        or not _person_flag(person, "latest_observation_current")
    )


def _strong_posture_drift_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Give a strong current head-away posture priority over affect labels."""

    return bool(
        _immediate_posture_drift_evidence(person, policy)
        or _far_crop_head_away_evidence(person, policy)
        or _small_gallery_head_away_evidence(person, policy)
        or _reliable_head_away_evidence(person, policy)
    )


def _far_crop_head_away_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Recover sustained head-away evidence from an enlarged distant face."""

    if (
        not str(person.get("detector_source", "")).endswith("_yunet_crop")
        or not _person_flag(person, "latest_observation_current")
        or not _person_flag(person, "latest_crop_pose_available")
        or _person_face_area(person) > policy.far_crop_face_area_max
        or _person_value(person, "crop_pose_rate") < policy.far_crop_pose_rate_min
    ):
        return False
    horizontal = max(
        abs(_person_value(person, "latest_crop_head_yaw_signed")),
        abs(_person_value(person, "latest_crop_gaze_x")),
    )
    vertical = max(
        abs(_person_value(person, "latest_crop_head_pitch_signed")),
        abs(_person_value(person, "latest_crop_gaze_y")),
    )
    if policy.far_crop_relative_pose_enabled:
        if _far_crop_personal_baseline_ready(person):
            horizontal = _far_crop_horizontal_delta(person)
            vertical = _far_crop_vertical_delta(person)
            return bool(
                horizontal >= policy.far_crop_relative_lookaway_yaw_min
                or vertical >= policy.far_crop_relative_vertical_pitch_min
                or _far_crop_downward_expression_evidence(person, policy)
            )
        return bool(
            _far_crop_uncalibrated_upward_evidence(person, policy)
            or horizontal >= policy.far_crop_uncalibrated_extreme_yaw_min
            or vertical >= policy.far_crop_uncalibrated_extreme_pitch_min
        )
    side_look = bool(
        horizontal >= policy.far_crop_lookaway_latest_yaw_min
        and _person_value(person, "crop_head_yaw_recent_mean")
        >= policy.far_crop_lookaway_recent_yaw_min
    )
    vertical_look = bool(
        vertical >= policy.far_crop_vertical_latest_pitch_min
        and _person_value(person, "crop_head_pitch_recent_mean")
        >= policy.far_crop_vertical_recent_pitch_min
    )
    return side_look or vertical_look


def _far_crop_side_turn_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Return true for an unmistakable current side profile in an enlarged crop."""

    if (
        not str(person.get("detector_source", "")).endswith("_yunet_crop")
        or not _person_flag(person, "latest_observation_current")
        or not _person_flag(person, "latest_crop_pose_available")
        or _person_face_area(person) > policy.far_crop_face_area_max
        or _person_value(person, "crop_pose_rate") < policy.far_crop_pose_rate_min
    ):
        return False
    horizontal = max(
        abs(_person_value(person, "latest_crop_head_yaw_signed")),
        abs(_person_value(person, "latest_crop_gaze_x")),
    )
    if policy.far_crop_relative_pose_enabled:
        if _far_crop_personal_baseline_ready(person):
            return bool(
                _far_crop_horizontal_delta(person)
                >= policy.far_crop_relative_lookaway_yaw_min
            )
        return horizontal >= policy.far_crop_uncalibrated_extreme_yaw_min
    return bool(
        horizontal >= policy.far_crop_lookaway_latest_yaw_min
        and _person_value(person, "crop_head_yaw_recent_mean")
        >= policy.far_crop_lookaway_recent_yaw_min
    )


def _confusion_screen_facing_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Allow confusion only while the current face remains screen-facing."""

    # Direct utility callers and historical rows may not have current-frame
    # metadata. Live product rows always do.
    if "latest_observation_current" not in person:
        return True
    if (
        not _person_flag(person, "latest_observation_current")
        or not _person_flag(person, "latest_expression_available")
    ):
        return False
    source = str(person.get("detector_source", ""))
    if source.endswith("_yunet_crop"):
        if not _person_flag(person, "latest_crop_pose_available"):
            return bool(
                abs(_person_value(person, "heuristic_head_yaw"))
                <= policy.confusion_screen_facing_crop_yaw_max
                and abs(_person_value(person, "heuristic_head_pitch_signed"))
                <= policy.confusion_screen_facing_crop_pitch_max
                and _person_value(person, "heuristic_forwardness")
                >= policy.confusion_screen_facing_forwardness_min
            )
        if (
            policy.far_crop_relative_pose_enabled
            and _far_crop_personal_baseline_ready(person)
        ):
            return bool(
                _far_crop_horizontal_delta(person)
                <= policy.far_crop_relative_screen_facing_yaw_max
                and _far_crop_vertical_delta(person)
                <= policy.far_crop_relative_screen_facing_pitch_max
            )
        return bool(
            abs(_person_value(person, "latest_crop_head_yaw_signed"))
            <= policy.confusion_screen_facing_crop_yaw_max
            and abs(_person_value(person, "latest_crop_head_pitch_signed"))
            <= policy.confusion_screen_facing_crop_pitch_max
            and abs(_person_value(person, "latest_crop_gaze_x"))
            <= policy.confusion_screen_facing_crop_gaze_x_max
            and abs(_person_value(person, "latest_crop_gaze_y"))
            <= policy.confusion_screen_facing_crop_gaze_y_max
        )
    if _person_flag(person, "raw_gallery_pose_available"):
        return bool(
            abs(_person_value(person, "latest_raw_head_yaw_signed"))
            <= policy.confusion_screen_facing_small_yaw_max
            and abs(_person_value(person, "latest_raw_head_pitch_signed"))
            <= policy.confusion_screen_facing_small_pitch_max
        )
    if _person_flag(person, "pose_evidence_reliable"):
        return bool(
            abs(_person_value(person, "heuristic_head_yaw"))
            <= policy.confusion_screen_facing_reliable_yaw_max
            and abs(_person_value(person, "heuristic_head_pitch_signed"))
            <= policy.confusion_screen_facing_reliable_pitch_max
            and _person_value(person, "heuristic_forwardness")
            >= policy.confusion_screen_facing_forwardness_min
        )
    return not source.startswith("opencv_")


def _immediate_posture_drift_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Return true for an extreme vertical pose or an unmistakable side profile."""

    source = str(person.get("detector_source", ""))
    direct_small_gallery_pose = bool(
        source.startswith("mediapipe_face_landmarker")
        and not source.endswith("_yunet_crop")
        and _person_flag(person, "raw_gallery_pose_available")
        and _person_flag(person, "latest_observation_current")
        and abs(_person_value(person, "latest_raw_head_pitch_signed"))
        >= policy.small_gallery_vertical_extreme_pitch_min
    )
    reliable_vertical_pose = bool(
        _person_flag(person, "pose_evidence_reliable")
        and "heuristic_head_pitch_signed" in person
        and abs(_person_value(person, "heuristic_head_pitch_signed"))
        >= policy.reliable_vertical_extreme_pitch_min
    )
    return bool(
        direct_small_gallery_pose
        or reliable_vertical_pose
        or _far_crop_side_turn_evidence(person, policy)
        or _profile_side_turn_evidence(person, policy)
    )


def _profile_side_turn_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Recognize a current profile or a corroborated transition into crop recovery."""

    source = str(person.get("detector_source", ""))
    current_yunet_profile = bool(
        source == "opencv_yunet"
        and _person_flag(person, "raw_gallery_pose_available")
        and _person_flag(person, "latest_observation_current")
        and abs(_person_value(person, "latest_raw_head_yaw_signed"))
        >= policy.small_gallery_profile_immediate_yaw_min
    )
    return bool(
        current_yunet_profile
        or _direct_oblique_side_turn_evidence(person, policy)
        or _crop_handoff_side_turn_evidence(person, policy)
    )


def _direct_oblique_side_turn_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Recover a clear side turn when direct yaw is compressed but face roll is large."""

    source = str(person.get("detector_source", ""))
    return bool(
        source.startswith("mediapipe_face_landmarker")
        and not source.endswith("_yunet_crop")
        and _person_flag(person, "raw_gallery_pose_available")
        and _person_flag(person, "latest_observation_current")
        and _person_value(person, "raw_gallery_pose_rate")
        >= policy.small_gallery_oblique_turn_pose_rate_min
        and abs(_person_value(person, "latest_raw_head_yaw_signed"))
        >= policy.small_gallery_oblique_turn_latest_yaw_min
        and _person_value(person, "raw_head_yaw_recent_mean")
        >= policy.small_gallery_oblique_turn_recent_yaw_min
        and abs(_person_value(person, "latest_head_tilt_signed"))
        >= policy.small_gallery_oblique_turn_tilt_min
    )


def _crop_handoff_side_turn_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Recover a clear turn while direct landmarks transition to a YuNet crop."""

    if not _low_dominant_crop_state(person, policy):
        return False
    return bool(
        _person_value(person, "raw_gallery_pose_rate")
        >= policy.small_gallery_crop_handoff_pose_rate_min
        and _person_value(person, "raw_head_yaw_recent_mean")
        >= policy.small_gallery_crop_handoff_recent_yaw_min
        and abs(_person_value(person, "latest_head_tilt_signed"))
        >= policy.small_gallery_crop_handoff_roll_min
    )


def _crop_profile_drift_continuation_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Bridge at most a few crop frames after a confirmed profile turn."""

    return _low_dominant_crop_state(person, policy)


def _gallery_posture_drift_entry_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Start a short detector-handoff hold only from a confirmed gallery posture."""

    return bool(
        policy.gallery_posture_handoff_enabled
        and (
            _direct_gallery_side_turn_evidence(person, policy)
            or _far_crop_uncalibrated_upward_evidence(person, policy)
        )
    )


def _gallery_posture_drift_continuation_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Bridge a confirmed turn or upward pose across brief detector handoffs."""

    if (
        not policy.gallery_posture_handoff_enabled
        or not _person_flag(person, "latest_observation_current")
    ):
        return False
    source = str(person.get("detector_source", ""))
    if source.endswith("_yunet_crop"):
        return bool(
            _person_flag(person, "latest_crop_pose_available")
            and _person_value(person, "crop_pose_rate")
            >= policy.gallery_upward_continuation_crop_pose_rate_min
            and _person_value(person, "latest_crop_head_pitch_signed")
            <= -policy.gallery_upward_continuation_crop_pitch_min
            and _person_value(person, "crop_head_pitch_recent_mean")
            >= policy.gallery_upward_continuation_crop_pitch_min
        )
    if not source.startswith("mediapipe_face_landmarker"):
        return False
    side_continues = bool(
        _person_flag(person, "raw_gallery_pose_available")
        and abs(_person_value(person, "latest_raw_head_yaw_signed"))
        >= policy.gallery_side_continuation_latest_yaw_min
        and _person_value(person, "raw_head_yaw_recent_mean")
        >= policy.gallery_side_continuation_recent_yaw_min
    )
    upward_handoff_continues = bool(
        _person_flag(person, "raw_gallery_pose_available")
        and _person_value(person, "crop_pose_rate")
        >= policy.gallery_upward_continuation_crop_pose_rate_min
        and abs(_person_value(person, "latest_raw_head_pitch_signed"))
        >= policy.gallery_upward_continuation_raw_pitch_min
        and _person_value(person, "raw_head_pitch_recent_mean")
        >= policy.gallery_upward_continuation_raw_pitch_min
    )
    return side_continues or upward_handoff_continues


def _low_dominant_crop_state(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Require current crop evidence and a conservative low-attention margin."""

    if (
        not str(person.get("detector_source", "")).endswith("_yunet_crop")
        or not _person_flag(person, "latest_observation_current")
    ):
        return False
    low = _person_value(person, "calibrator_prob_low_re_engage")
    confusion = _person_value(person, "calibrator_prob_confused")
    engaged = _person_value(person, "calibrator_prob_engaged") + _person_value(
        person, "calibrator_prob_highly_engaged"
    )
    return bool(
        low >= policy.small_gallery_crop_handoff_low_probability_min
        and low >= confusion + policy.small_gallery_crop_handoff_low_margin
        and engaged <= policy.small_gallery_crop_handoff_engaged_probability_max
    )


def _small_gallery_head_away_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Recover sustained yaw or vertical pose from a directly detected small face."""

    source = str(person.get("detector_source", ""))
    buffered_upward_look = bool(
        source.startswith("mediapipe_face_landmarker")
        and _person_flag(person, "latest_observation_current")
        and _person_value(person, "raw_gallery_pose_rate")
        >= policy.small_gallery_upward_buffered_pose_rate_min
        and _person_value(person, "raw_head_pitch_upward_peak")
        <= policy.small_gallery_upward_peak_pitch_max
        and _person_value(person, "raw_head_pitch_recent_signed_mean")
        <= policy.small_gallery_upward_recent_signed_mean_max
    )
    if (
        not (
            source.startswith("mediapipe_face_landmarker")
            or source == "opencv_yunet"
        )
        or source.endswith("_yunet_crop")
        or not _person_flag(person, "raw_gallery_pose_available")
        or not _person_flag(person, "latest_observation_current")
    ):
        return buffered_upward_look
    side_look = bool(
        abs(_person_value(person, "latest_raw_head_yaw_signed"))
        >= policy.small_gallery_lookaway_latest_yaw_min
        and max(
            _person_value(person, "raw_head_yaw_recent_mean"),
            _person_value(person, "raw_head_yaw_mean"),
        )
        >= policy.small_gallery_lookaway_mean_yaw_min
        and _person_value(person, "raw_gallery_pose_rate")
        >= policy.small_gallery_lookaway_pose_rate_min
        and _person_value(person, "raw_head_yaw_sustained_rate")
        >= policy.small_gallery_lookaway_sustained_rate_min
    )
    symmetric_direct_side_look = bool(
        policy.direct_gallery_symmetric_yaw_enabled
        and source.startswith("mediapipe_face_landmarker")
        and abs(_person_value(person, "latest_raw_head_yaw_signed"))
        >= policy.direct_gallery_side_latest_yaw_min
        and _person_value(person, "raw_head_yaw_recent_mean")
        >= policy.direct_gallery_side_recent_yaw_min
        and _person_value(person, "raw_gallery_pose_rate")
        >= policy.direct_gallery_side_pose_rate_min
    )
    vertical_look = bool(
        source.startswith("mediapipe_face_landmarker")
        and abs(_person_value(person, "latest_raw_head_pitch_signed"))
        >= policy.small_gallery_vertical_latest_pitch_min
        and _person_value(person, "raw_head_pitch_recent_mean")
        >= policy.small_gallery_vertical_recent_pitch_min
        and _person_value(person, "raw_gallery_pose_rate")
        >= policy.small_gallery_lookaway_pose_rate_min
        and _person_value(person, "raw_head_pitch_sustained_rate")
        >= policy.small_gallery_vertical_sustained_rate_min
    )
    return bool(
        side_look
        or symmetric_direct_side_look
        or vertical_look
        or buffered_upward_look
    )


def _reliable_head_away_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Use calibrated full-face pose only when the detector marks it reliable."""

    if not _person_flag(person, "pose_evidence_reliable"):
        return False
    side_look = bool(
        "heuristic_head_yaw" in person
        and abs(_person_value(person, "heuristic_head_yaw"))
        >= policy.reliable_head_away_yaw_min
    )
    vertical_look = bool(
        "heuristic_head_pitch_signed" in person
        and abs(_person_value(person, "heuristic_head_pitch_signed"))
        >= policy.reliable_vertical_pitch_min
    )
    return side_look or vertical_look


def _downward_attention_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Recognize either deep head-down pose or a corroborated moderate down-facing pose."""

    # Crop-local pitch is suitable for bounded expression checks, but it is not
    # calibrated to the close-up camera geometry used by the phone-down policy.
    pose_reliable = person.get("pose_evidence_reliable", True)
    if isinstance(pose_reliable, str):
        pose_reliable = pose_reliable.strip().lower() not in {"0", "false", "no", "off"}
    if not bool(pose_reliable) or str(person.get("detector_source", "")).endswith("_yunet_crop"):
        return False
    required_pose_fields = {
        "heuristic_head_pitch_signed",
        "heuristic_forwardness",
        "heuristic_head_tilt",
    }
    if not required_pose_fields.issubset(person):
        return False
    signed_pitch = _person_value(person, "heuristic_head_pitch_signed")
    forwardness = _person_value(person, "heuristic_forwardness")
    baseline_ready = _person_flag(person, "signalroom_personal_baseline_ready")
    baseline_band = str(person.get("signalroom_personal_baseline_band", ""))
    baseline_samples = int(_person_value(person, "signalroom_personal_baseline_samples"))
    relative_pitch = max(_person_value(person, "signalroom_head_pitch_delta"), 0.0)
    forwardness_drop = max(
        _person_value(person, "signalroom_forwardness_drop"),
        0.0,
    )
    bounded_tilt = bool(
        abs(_person_value(person, "heuristic_head_tilt"))
        <= policy.downward_attention_head_tilt_max
    )
    if baseline_ready:
        relative_pose = bool(
            relative_pitch >= policy.personal_relative_downward_pitch_min
            and forwardness_drop
            >= policy.personal_relative_downward_forwardness_drop_min
        )
        relative_extreme = bool(
            relative_pitch >= policy.personal_relative_extreme_downward_pitch_min
        )
        deep_downward_pose = bool((relative_pose or relative_extreme) and bounded_tilt)
        phone_gaze_pose = bool(
            relative_pitch >= policy.personal_relative_downward_pitch_min * 0.65
            and forwardness_drop
            >= policy.personal_relative_downward_forwardness_drop_min * 0.50
            and _person_value(person, "heuristic_eye_closed")
            >= policy.phone_gaze_eye_closed_min
            and _person_value(person, "heuristic_eye_squint")
            >= policy.phone_gaze_eye_squint_min
            and bounded_tilt
        )
        corroborated_downward_pose = bool(
            relative_pitch >= policy.personal_relative_downward_pitch_min * 0.65
            and _person_value(person, "heuristic_eye_closed")
            >= policy.downward_attention_eye_closed_min
            and _person_value(person, "heuristic_brow_down")
            >= policy.downward_attention_brow_down_min
            and forwardness_drop
            >= policy.personal_relative_downward_forwardness_drop_min * 0.50
            and bounded_tilt
        )
    else:
        warming_close_baseline = bool(
            baseline_band == "close"
            and baseline_samples < policy.personal_baseline_min_samples
        )
        deep_downward_pose = bool(
            signed_pitch
            >= (
                policy.close_warmup_downward_pitch_min
                if warming_close_baseline
                else policy.deep_downward_attention_head_pitch_min
            )
            and forwardness
            <= (
                policy.close_warmup_forwardness_max
                if warming_close_baseline
                else policy.deep_downward_attention_forwardness_max
            )
            and bounded_tilt
        )
        phone_gaze_pose = bool(
            signed_pitch >= policy.phone_gaze_head_pitch_min
            and forwardness <= policy.phone_gaze_forwardness_max
            and _person_value(person, "heuristic_eye_closed")
            >= policy.phone_gaze_eye_closed_min
            and _person_value(person, "heuristic_eye_squint")
            >= policy.phone_gaze_eye_squint_min
            and bounded_tilt
        )
        corroborated_downward_pose = bool(
            signed_pitch >= policy.downward_attention_head_pitch_min
            and _person_value(person, "heuristic_eye_closed")
            >= policy.downward_attention_eye_closed_min
            and _person_value(person, "heuristic_brow_down")
            >= policy.downward_attention_brow_down_min
            and forwardness <= policy.downward_attention_forwardness_max
            and bounded_tilt
        )
    return deep_downward_pose or phone_gaze_pose or corroborated_downward_pose


def _as_drift_feedback(
    person: Mapping[str, object],
    decision: str,
    reason: str,
) -> dict[str, object]:
    output = dict(person)
    low_probability = _person_value(output, "calibrator_prob_low_re_engage")
    message = "Sustained low-attention cues are visible. Bring this participant back in."
    output.update(
        {
            "pre_signalroom_feedback_3class": str(output.get("feedback_3class", "")),
            "pre_signalroom_policy_status": str(output.get("policy_status", "")),
            "feedback_3class": "low_re_engage",
            "feedback_binary": "re_engage",
            "feedback_action": "re_engage",
            "policy_status": "show_feedback",
            "policy_message": message,
            "presenter_message": message,
            "confidence": round(max(0.55, low_probability), 8),
            "signalroom_decision": decision,
            "signalroom_reason": reason,
        }
    )
    return output


def _strong_drift_releases_confusion(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    return bool(
        _strong_drift_evidence(person, policy)
        and _person_value(person, "calibrator_prob_low_re_engage")
        >= policy.confusion_immediate_drift_probability_min
    )


def _supported_head_concern_candidate(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Return true only when head support accompanies low-attention evidence."""

    pose_reliable = person.get("pose_evidence_reliable", True)
    if isinstance(pose_reliable, str):
        pose_reliable = pose_reliable.strip().lower() not in {"0", "false", "no", "off"}
    if not bool(pose_reliable):
        return False
    if str(person.get("feedback_3class", "")) == "confused":
        return False
    if _person_value(person, "heuristic_head_support") < policy.head_support_min:
        return False
    low = _person_value(person, "calibrator_prob_low_re_engage")
    confusion = _person_value(person, "calibrator_prob_confused")
    probability_evidence = bool(
        low >= policy.head_support_low_probability_min
        and low >= confusion + policy.head_support_low_margin
    )
    head_down_evidence = bool(
        abs(_person_value(person, "heuristic_head_pitch")) >= policy.head_support_head_down_pitch_min
        and _person_value(person, "heuristic_eye_closed") >= policy.head_support_eye_closed_min
        and _person_value(person, "heuristic_forwardness") <= policy.head_support_forwardness_max + 0.10
    )
    off_screen_evidence = bool(
        _person_value(person, "heuristic_forwardness") <= policy.head_support_forwardness_max
        and low >= 0.30
    )
    return probability_evidence or head_down_evidence or off_screen_evidence


def _uncalibrated_close_drift_candidate(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Avoid a one-frame close-up concern before a neutral reference is available."""

    if (
        str(person.get("feedback_3class", "")) != "low_re_engage"
        or str(person.get("policy_status", "")) != "show_feedback"
        or str(person.get("signalroom_personal_baseline_band", "")) != "close"
        or _person_flag(person, "signalroom_personal_baseline_ready")
    ):
        return False
    visual_engaged = _person_value(person, "prob_2") + _person_value(person, "prob_3")
    if (
        visual_engaged < policy.drift_visual_engaged_min
        or _person_value(person, "calibrator_prob_low_re_engage")
        >= policy.personal_close_static_low_probability_min
        or abs(_person_value(person, "heuristic_head_yaw")) >= policy.drift_side_yaw_min
        or _person_value(person, "heuristic_head_support") >= policy.head_support_min
    ):
        return False
    return not (
        _strong_posture_drift_evidence(person, policy)
        or _downward_attention_evidence(person, policy)
    )


def _calibrated_close_drift_candidate(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Keep a calibrated frontal screen stare from becoming static low attention."""

    if (
        str(person.get("feedback_3class", "")) != "low_re_engage"
        or str(person.get("policy_status", "")) != "show_feedback"
        or str(person.get("signalroom_personal_baseline_band", "")) != "close"
        or not _person_flag(person, "signalroom_personal_baseline_ready")
    ):
        return False
    visual_engaged = _person_value(person, "prob_2") + _person_value(person, "prob_3")
    if (
        visual_engaged < policy.drift_visual_engaged_min
        or _person_value(person, "calibrator_prob_low_re_engage")
        >= policy.personal_close_static_low_probability_min
        or _person_value(person, "heuristic_head_support") >= policy.head_support_min
    ):
        return False
    return not (
        _strong_posture_drift_evidence(person, policy)
        or _downward_attention_evidence(person, policy)
    )


def _gaze_only_drift_candidate(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Return true when gaze, rather than head pose, caused a drift override."""

    required_pose_fields = {
        "heuristic_head_pitch",
        "heuristic_head_yaw",
        "heuristic_eye_closed",
    }
    if not required_pose_fields.issubset(person):
        return False
    if str(person.get("feedback_3class", "")) != "low_re_engage":
        return False
    if str(person.get("policy_status", "")) != "show_feedback":
        return False
    if str(person.get("natural_guard_decision", "")) not in {
        "confirmed_head_away_concern",
        "promoted_head_away_concern",
    }:
        return False
    visual_engaged = _person_value(person, "prob_2") + _person_value(person, "prob_3")
    if visual_engaged < policy.drift_visual_engaged_min:
        return False
    if abs(_person_value(person, "heuristic_head_yaw")) >= policy.drift_side_yaw_min:
        return False
    head_down = bool(
        abs(_person_value(person, "heuristic_head_pitch")) >= policy.drift_down_pitch_min
        and _person_value(person, "heuristic_eye_closed") >= policy.drift_down_eye_closed_min
    )
    if head_down:
        return False
    return not _strong_drift_evidence(person, policy)


def _high_engagement_candidate(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Return true for sustained positive cues represented in checkpoint data."""

    if str(person.get("feedback_3class", "")) not in {"engaged", "highly_engaged"}:
        return False
    if str(person.get("policy_status", "")) == "no_strong_signal":
        return False
    if _strong_posture_drift_evidence(person, policy):
        return False
    if _downward_attention_evidence(person, policy):
        return False
    if (
        _person_value(person, "calibrator_prob_low_re_engage")
        >= policy.high_engagement_concern_probability_max
        or _person_value(person, "calibrator_prob_confused")
        >= policy.high_engagement_concern_probability_max
    ):
        return False
    positive_probability = bool(
        _person_value(person, "calibrator_prob_highly_engaged")
        >= policy.high_engagement_probability_min
        or _person_value(person, "prob_3") >= policy.high_engagement_raw_probability_min
    )
    positive_cue = bool(
        positive_probability
        and _person_value(person, "heuristic_smile") >= policy.high_engagement_smile_min
    )
    return bool(
        positive_cue
        and _person_value(person, "heuristic_forwardness") >= policy.high_engagement_forwardness_min
        and _person_value(person, "heuristic_stability") >= policy.high_engagement_stability_min
        and abs(_person_value(person, "heuristic_head_pitch")) <= policy.high_engagement_head_pitch_max
        and _person_value(person, "heuristic_eye_closed") <= policy.high_engagement_eye_closed_max
        and _person_value(person, "heuristic_brow_down") <= policy.high_engagement_brow_down_max
    )


def _is_reliable_cue(person: Mapping[str, object]) -> bool:
    return bool(
        str(person.get("feedback_3class", "")) in ALLOWED_STATES
        and str(person.get("policy_status", "")) != "no_strong_signal"
    )


def _current_cue_contradicts_recent(
    current: Mapping[str, object],
    cached: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    cached_person = cached.get("person")
    if not isinstance(cached_person, Mapping):
        return False
    cached_state = str(cached_person.get("feedback_3class", ""))
    if (
        _strong_posture_drift_evidence(current, policy)
        or _downward_attention_evidence(current, policy)
    ):
        return cached_state in {"engaged", "highly_engaged", "confused"}
    if _latest_relaxed_following_evidence(current, policy):
        return cached_state in {"low_re_engage", "confused"}
    return bool(
        cached_state == "confused"
        and _person_flag(current, "signalroom_personal_baseline_ready")
        and not _personal_confusion_expression_change(current, policy)
    )


def _merge_recent_state(
    current: Mapping[str, object],
    cached: Mapping[str, object],
    age: float,
) -> dict[str, object]:
    cached_person = cached.get("person")
    if not isinstance(cached_person, Mapping):
        return dict(current)
    output = dict(current)
    state_fields = (
        "feedback_3class",
        "feedback_binary",
        "feedback_action",
        "confidence",
        "policy_status",
        "policy_message",
        "presenter_message",
    )
    for field in state_fields:
        if field in cached_person:
            output[field] = cached_person[field]
    output.update(
        {
            "visible_now": True,
            "tracking_status": "current_face_recent_state",
            "cue_age_seconds": round(float(age), 3),
            "signalroom_decision": "retained_recent_reliable_cue",
            "signalroom_reason": "current face visible but the newest classification was inconclusive",
        }
    )
    return output


def _recent_cue_person(
    person: Mapping[str, object],
    age: float,
    hold_seconds: float,
) -> dict[str, object]:
    output = dict(person)
    confidence = _person_value(output, "confidence")
    decay = max(0.55, 1.0 - 0.45 * float(age) / max(float(hold_seconds), 0.001))
    output.update(
        {
            "visible_now": False,
            "tracking_status": "recent_cue",
            "cue_age_seconds": round(float(age), 3),
            "confidence": round(confidence * decay, 8),
            "signalroom_decision": "retained_recent_reliable_cue",
            "signalroom_reason": "brief detector gap within the product continuity window",
        }
    )
    return output


def _person_value(person: Mapping[str, object], key: str) -> float:
    try:
        return float(person.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _person_flag(person: Mapping[str, object], key: str) -> bool:
    value = person.get(key, False)
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "no", "off"}
    return bool(value)


def _person_face_area(person: Mapping[str, object]) -> float:
    width = max(
        _person_value(person, "bbox_right") - _person_value(person, "bbox_left"),
        0.0,
    )
    height = max(
        _person_value(person, "bbox_bottom") - _person_value(person, "bbox_top"),
        0.0,
    )
    return width * height


def _personal_baseline_band(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> str:
    area = _person_face_area(person)
    if area <= 0.0:
        return "unknown"
    if area >= policy.personal_baseline_close_face_area_min:
        return "close"
    if area <= policy.personal_baseline_far_face_area_max:
        return "far"
    return "standard"


def _personal_baseline_observation_family(person: Mapping[str, object]) -> str:
    if str(person.get("detector_source", "")).endswith("_yunet_crop"):
        return "crop"
    return "direct"


def _personal_baseline_candidate(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
    *,
    strict: bool,
) -> bool:
    """Use only current, screen-facing checkpoint-following frames as neutral evidence."""

    source = str(person.get("detector_source", ""))
    is_far_crop = source.endswith("_yunet_crop")
    if (
        str(person.get("feedback_3class", "")) not in {"engaged", "highly_engaged"}
        or not _person_flag(person, "latest_observation_current")
        or not _person_flag(person, "latest_expression_available")
        or not source.startswith("mediapipe_face_landmarker")
        or source.startswith("opencv_")
        or (is_far_crop and not policy.far_crop_personal_baseline_enabled)
    ):
        return False
    if is_far_crop:
        pose_is_usable = bool(
            _person_flag(person, "latest_crop_pose_available")
            and _person_value(person, "crop_pose_rate") >= policy.far_crop_pose_rate_min
            and abs(_person_value(person, "latest_crop_head_yaw_signed"))
            <= policy.far_crop_personal_baseline_yaw_max
            and abs(_person_value(person, "latest_crop_head_pitch_signed"))
            <= policy.far_crop_personal_baseline_pitch_max
        )
    else:
        pose_is_usable = bool(
            abs(_person_value(person, "heuristic_head_yaw"))
            <= policy.personal_baseline_yaw_max
            and abs(_person_value(person, "heuristic_head_pitch_signed"))
            <= policy.personal_baseline_pitch_max
        )
    if (
        _far_crop_uncalibrated_upward_evidence(person, policy)
        or _direct_gallery_side_turn_evidence(person, policy)
    ):
        return False
    if not pose_is_usable or (
        abs(_person_value(person, "heuristic_head_tilt")) > policy.personal_baseline_tilt_max
        or abs(_person_value(person, "latest_head_tilt_signed"))
        > policy.personal_baseline_tilt_max
        or _person_value(person, "latest_brow_down")
        > policy.personal_baseline_latest_brow_down_max
        or _person_value(person, "latest_frown")
        > policy.personal_baseline_latest_frown_max
    ):
        return False
    low = _person_value(person, "calibrator_prob_low_re_engage")
    confusion = _person_value(person, "calibrator_prob_confused")
    if (
        low > policy.personal_baseline_initial_low_max
        or confusion > policy.personal_baseline_initial_confusion_max
    ):
        return False
    if not strict:
        return True
    engaged = _person_value(person, "calibrator_prob_engaged") + _person_value(
        person, "calibrator_prob_highly_engaged"
    )
    return bool(
        low <= policy.personal_baseline_update_concern_max
        and confusion <= policy.personal_baseline_update_concern_max
        and engaged >= policy.personal_baseline_update_engaged_min
    )


def _personal_baseline_measurement(person: Mapping[str, object]) -> dict[str, float]:
    measurement = {
        "face_area": _person_face_area(person),
        "head_pitch": _person_value(person, "heuristic_head_pitch_signed"),
        "forwardness": _person_value(person, "heuristic_forwardness"),
        "eye_squint": _person_value(person, "heuristic_eye_squint"),
        "eye_closed": _person_value(person, "heuristic_eye_closed"),
        "brow_down": _person_value(person, "heuristic_brow_down"),
        "frown": _person_value(person, "heuristic_frown"),
        "head_tilt": abs(_person_value(person, "heuristic_head_tilt")),
        "latest_eye_squint": _person_value(person, "latest_eye_squint"),
        "latest_eye_closed": _person_value(person, "latest_eye_closed"),
        "latest_brow_down": _person_value(person, "latest_brow_down"),
        "latest_frown": _person_value(person, "latest_frown"),
        "latest_head_tilt": abs(_person_value(person, "latest_head_tilt_signed")),
    }
    if str(person.get("detector_source", "")).endswith("_yunet_crop"):
        measurement.update(
            {
                "crop_head_yaw": _person_value(person, "latest_crop_head_yaw_signed"),
                "crop_head_pitch": _person_value(person, "latest_crop_head_pitch_signed"),
                "crop_gaze_x": _person_value(person, "latest_crop_gaze_x"),
                "crop_gaze_y": _person_value(person, "latest_crop_gaze_y"),
                "confusion_probability": _person_value(
                    person,
                    "calibrator_prob_confused",
                ),
            }
        )
    return measurement


def _attach_personal_baseline_deltas(
    person: dict[str, object],
    neutral: Mapping[str, float],
) -> None:
    for name, value in neutral.items():
        person[f"signalroom_neutral_{name}"] = round(float(value), 8)
    person["signalroom_head_pitch_delta"] = round(
        _person_value(person, "heuristic_head_pitch_signed") - neutral["head_pitch"],
        8,
    )
    person["signalroom_forwardness_drop"] = round(
        neutral["forwardness"] - _person_value(person, "heuristic_forwardness"),
        8,
    )
    person["signalroom_eye_squint_delta"] = round(
        max(
            _person_value(person, "heuristic_eye_squint") - neutral["eye_squint"],
            _person_value(person, "latest_eye_squint") - neutral["latest_eye_squint"],
        ),
        8,
    )
    person["signalroom_eye_closed_delta"] = round(
        max(
            _person_value(person, "heuristic_eye_closed") - neutral["eye_closed"],
            _person_value(person, "latest_eye_closed") - neutral["latest_eye_closed"],
        ),
        8,
    )
    person["signalroom_brow_down_delta"] = round(
        max(
            _person_value(person, "heuristic_brow_down") - neutral["brow_down"],
            _person_value(person, "latest_brow_down") - neutral["latest_brow_down"],
        ),
        8,
    )
    person["signalroom_frown_delta"] = round(
        max(
            _person_value(person, "heuristic_frown") - neutral["frown"],
            _person_value(person, "latest_frown") - neutral["latest_frown"],
        ),
        8,
    )
    person["signalroom_head_tilt_delta"] = round(
        max(
            abs(_person_value(person, "heuristic_head_tilt")) - neutral["head_tilt"],
            abs(_person_value(person, "latest_head_tilt_signed"))
            - neutral["latest_head_tilt"],
        ),
        8,
    )
    person["signalroom_face_area_ratio"] = round(
        _person_face_area(person) / max(neutral["face_area"], 1e-8),
        8,
    )
    if "crop_head_yaw" in neutral:
        person["signalroom_crop_head_yaw_delta"] = round(
            _person_value(person, "latest_crop_head_yaw_signed")
            - neutral["crop_head_yaw"],
            8,
        )
        person["signalroom_crop_head_pitch_delta"] = round(
            _person_value(person, "latest_crop_head_pitch_signed")
            - neutral["crop_head_pitch"],
            8,
        )
        person["signalroom_crop_gaze_x_delta"] = round(
            _person_value(person, "latest_crop_gaze_x") - neutral["crop_gaze_x"],
            8,
        )
        person["signalroom_crop_gaze_y_delta"] = round(
            _person_value(person, "latest_crop_gaze_y") - neutral["crop_gaze_y"],
            8,
        )
        person["signalroom_confusion_probability_delta"] = round(
            _person_value(person, "calibrator_prob_confused")
            - neutral["confusion_probability"],
            8,
        )


def _far_crop_personal_baseline_ready(person: Mapping[str, object]) -> bool:
    return bool(
        _person_flag(person, "signalroom_personal_baseline_ready")
        and str(person.get("signalroom_personal_baseline_band", "")) == "far"
        and "signalroom_neutral_crop_head_yaw" in person
        and "signalroom_neutral_crop_head_pitch" in person
    )


def _far_crop_uncalibrated_upward_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Recognize a sustained upward crop handoff before a neutral crop exists."""

    return bool(
        policy.far_crop_uncalibrated_upward_enabled
        and str(person.get("detector_source", "")).endswith("_yunet_crop")
        and _person_flag(person, "latest_observation_current")
        and _person_flag(person, "latest_crop_pose_available")
        and _person_value(person, "crop_pose_rate")
        >= policy.far_crop_uncalibrated_upward_pose_rate_min
        and _person_value(person, "latest_crop_head_pitch_signed")
        <= policy.far_crop_uncalibrated_upward_pitch_max
        and _person_value(person, "crop_head_pitch_recent_mean")
        >= policy.far_crop_uncalibrated_upward_recent_pitch_min
    )


def _direct_gallery_side_turn_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Return a sign-symmetric direct-face yaw cue without relying on face roll."""

    source = str(person.get("detector_source", ""))
    return bool(
        policy.direct_gallery_symmetric_yaw_enabled
        and source.startswith("mediapipe_face_landmarker")
        and not source.endswith("_yunet_crop")
        and _person_flag(person, "raw_gallery_pose_available")
        and _person_flag(person, "latest_observation_current")
        and abs(_person_value(person, "latest_raw_head_yaw_signed"))
        >= policy.direct_gallery_side_latest_yaw_min
        and _person_value(person, "raw_head_yaw_recent_mean")
        >= policy.direct_gallery_side_recent_yaw_min
        and _person_value(person, "raw_gallery_pose_rate")
        >= policy.direct_gallery_side_pose_rate_min
    )


def _far_crop_horizontal_delta(person: Mapping[str, object]) -> float:
    return max(
        abs(_person_value(person, "signalroom_crop_head_yaw_delta")),
        abs(_person_value(person, "signalroom_crop_gaze_x_delta")),
    )


def _far_crop_vertical_delta(person: Mapping[str, object]) -> float:
    return max(
        abs(_person_value(person, "signalroom_crop_head_pitch_delta")),
        abs(_person_value(person, "signalroom_crop_gaze_y_delta")),
    )


def _far_crop_downward_expression_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    return bool(
        _far_crop_vertical_delta(person)
        >= policy.far_crop_downward_relative_pitch_min
        and _person_value(person, "heuristic_eye_closed")
        >= policy.far_crop_downward_eye_closed_min
        and _person_value(person, "calibrator_prob_confused")
        <= policy.far_crop_downward_confusion_max
    )


def _personal_relative_confusion_probability_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    return bool(
        _person_flag(person, "signalroom_personal_baseline_ready")
        and _person_value(person, "calibrator_prob_confused")
        >= policy.personal_confusion_probability_min
        and _person_value(person, "signalroom_confusion_probability_delta")
        >= policy.personal_confusion_probability_delta_min
    )


def _personal_relative_confusion_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    if not str(person.get("detector_source", "")).endswith("_yunet_crop"):
        return False
    if not _personal_relative_confusion_expression_evidence(person, policy):
        return False
    return bool(
        _personal_relative_confusion_probability_evidence(person, policy)
        or (
            _person_flag(person, "signalroom_personal_baseline_ready")
            and _person_value(person, "calibrator_prob_confused")
            >= policy.personal_confusion_strong_probability_min
        )
    )


def _personal_relative_confusion_expression_evidence(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    eye_pair = bool(
        _person_value(person, "signalroom_eye_squint_delta")
        >= policy.personal_confusion_squint_delta_min
        and (
            _person_value(person, "signalroom_eye_closed_delta")
            >= policy.personal_confusion_eye_closed_delta_min
            or _person_value(person, "signalroom_brow_down_delta")
            >= policy.personal_confusion_brow_down_delta_min
            or _person_value(person, "signalroom_frown_delta")
            >= policy.personal_confusion_frown_delta_min
        )
    )
    tilted_expression = bool(
        _person_value(person, "signalroom_head_tilt_delta")
        >= policy.personal_confusion_tilt_delta_min
        and (
            _person_value(person, "signalroom_eye_closed_delta")
            >= policy.personal_confusion_eye_closed_delta_min
            or _person_value(person, "signalroom_brow_down_delta")
            >= policy.personal_confusion_brow_down_delta_min
            or _person_value(person, "signalroom_frown_delta")
            >= policy.personal_confusion_frown_delta_min
        )
    )
    return eye_pair or tilted_expression


def _personal_confusion_expression_change(
    person: Mapping[str, object],
    policy: SignalRoomLivePolicy,
) -> bool:
    """Reject person-specific neutral squint while retaining changed expressions."""

    if not _person_flag(person, "signalroom_personal_baseline_ready"):
        return True
    expression_change = bool(
        _person_value(person, "signalroom_eye_squint_delta")
        >= policy.personal_confusion_squint_delta_min
        or _person_value(person, "signalroom_eye_closed_delta")
        >= policy.personal_confusion_eye_closed_delta_min
        or _person_value(person, "signalroom_brow_down_delta")
        >= policy.personal_confusion_brow_down_delta_min
        or _person_value(person, "signalroom_frown_delta")
        >= policy.personal_confusion_frown_delta_min
    )
    tilted_expression = bool(
        _person_value(person, "signalroom_head_tilt_delta")
        >= policy.personal_confusion_tilt_delta_min
        and max(
            _person_value(person, "signalroom_eye_closed_delta"),
            _person_value(person, "signalroom_brow_down_delta"),
            _person_value(person, "signalroom_frown_delta"),
        )
        >= min(
            policy.personal_confusion_eye_closed_delta_min,
            policy.personal_confusion_brow_down_delta_min,
        )
    )
    return expression_change or tilted_expression


def _sequence_length(value: object) -> int:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return 0
    return len(value)


def _next_auto_face_capacity(current_capacity: int, detected_count: int) -> int:
    """Grow detector capacity only when the active tier is nearly full."""

    current = max(int(current_capacity), AUTO_FACE_CAPACITY_TIERS[0])
    detected = max(int(detected_count), 0)
    if current <= AUTO_FACE_CAPACITY_TIERS[0] and detected >= 3:
        return AUTO_FACE_CAPACITY_TIERS[1]
    if current <= AUTO_FACE_CAPACITY_TIERS[1] and detected >= 12:
        return AUTO_FACE_CAPACITY_TIERS[2]
    return min(current, AUTO_FACE_CAPACITY_TIERS[-1])


def _sanitize_people(value: object, captured_at: float, page_index: int) -> list[dict[str, object]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    output = []
    for index, person in enumerate(value, start=1):
        if not isinstance(person, Mapping):
            continue
        member_id = str(person.get("audience_member_id", f"person_{index}"))
        public_person = {key: item for key, item in dict(person).items() if key != "display_name"}
        output.append(
            {
                **public_person,
                "participant_key": f"page_{page_index}:{member_id}",
                "captured_at": round(float(captured_at), 3),
                "page_index": int(page_index),
            }
        )
    return output


def _deduplicate_signalroom_people(
    people: Sequence[Mapping[str, object]],
    expected_participants: int,
) -> list[dict[str, object]]:
    """Remove one-face fragments and honor the configured visible-person cap."""

    def bbox(person: Mapping[str, object]) -> tuple[float, float, float, float]:
        return (
            _person_value(person, "bbox_left"),
            _person_value(person, "bbox_top"),
            _person_value(person, "bbox_right"),
            _person_value(person, "bbox_bottom"),
        )

    def area(person: Mapping[str, object]) -> float:
        left, top, right, bottom = bbox(person)
        return max(0.0, right - left) * max(0.0, bottom - top)

    def source_priority(person: Mapping[str, object]) -> int:
        source = str(person.get("detector_source", ""))
        return 2 if source.startswith("mediapipe_face_landmarker") else 1 if source.startswith("opencv_") else 0

    def same_fragment(first: Mapping[str, object], second: Mapping[str, object]) -> bool:
        first_left, first_top, first_right, first_bottom = bbox(first)
        second_left, second_top, second_right, second_bottom = bbox(second)
        if first_top > second_top:
            return same_fragment(second, first)
        first_width = max(first_right - first_left, 1e-6)
        first_height = max(first_bottom - first_top, 1e-6)
        second_width = max(second_right - second_left, 1e-6)
        second_height = max(second_bottom - second_top, 1e-6)
        size_ratio = min(first_width * first_height, second_width * second_height) / max(
            first_width * first_height,
            second_width * second_height,
            1e-6,
        )
        overlap = max(0.0, min(first_right, second_right) - max(first_left, second_left))
        overlap_ratio = overlap / max(min(first_width, second_width), 1e-6)
        center_delta_x = abs((first_left + first_right - second_left - second_right) / 2.0)
        vertical_gap = second_top - first_bottom
        center_delta_y = abs((first_top + first_bottom - second_top - second_bottom) / 2.0)
        return bool(
            0.45 <= size_ratio <= 0.85
            and overlap_ratio >= 0.75
            and center_delta_x <= 0.20 * max(first_width, second_width)
            and -0.12 * first_height <= vertical_gap <= 0.35 * first_height
            and 0.65 * first_height <= center_delta_y <= 1.25 * first_height
        )

    ranked = sorted(
        (dict(person) for person in people),
        key=lambda person: (
            bool(person.get("visible_now", True)),
            source_priority(person),
            area(person),
            _person_value(person, "detection_rate"),
        ),
        reverse=True,
    )
    kept: list[dict[str, object]] = []
    for person in ranked:
        duplicate_index = next(
            (index for index, existing in enumerate(kept) if same_fragment(existing, person)),
            None,
        )
        if duplicate_index is None:
            kept.append(person)
            continue
        existing = dict(kept[duplicate_index])
        first = bbox(existing)
        second = bbox(person)
        existing.update(
            {
                "bbox_left": min(first[0], second[0]),
                "bbox_top": min(first[1], second[1]),
                "bbox_right": max(first[2], second[2]),
                "bbox_bottom": max(first[3], second[3]),
                "signalroom_detection_decision": "collapsed_face_fragment",
                "signalroom_detection_reason": "aligned upper-face and lower-mouth detections represented one person",
            }
        )
        kept[duplicate_index] = existing
    limit = max(1, int(expected_participants))
    return sorted(kept[:limit], key=lambda person: _person_value(person, "bbox_left"))


def _sample_has_visible_cue(sample: Mapping[str, object]) -> bool:
    measurable = sample.get("measurable_people")
    if measurable is not None:
        return float(measurable or 0.0) > 0.0
    return float(sample.get("coverage_rate", 0.0) or 0.0) > 0.0


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _as_int(value: object, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc


def _as_float(value: object, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
