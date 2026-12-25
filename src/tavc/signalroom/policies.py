"""Named SignalRoom policy variants and the selected product default."""

from __future__ import annotations

from dataclasses import replace

from tavc.signalroom.sessions import SignalRoomLivePolicy


LIVE_V20_POLICY_ID = "live_v20"
GALLERY_VNEXT_POLICY_ID = "gallery_person_relative_v1"
GALLERY_CONFUSION_SPECIALIST_POLICY_ID = "gallery_confusion_specialist_v1"
DEFAULT_SIGNALROOM_POLICY_ID = GALLERY_VNEXT_POLICY_ID
SUPPORTED_SIGNALROOM_POLICY_IDS = frozenset(
    {
        LIVE_V20_POLICY_ID,
        GALLERY_VNEXT_POLICY_ID,
        GALLERY_CONFUSION_SPECIALIST_POLICY_ID,
    }
)


def gallery_vnext_policy() -> SignalRoomLivePolicy:
    """Return the validated person-relative small-gallery policy."""

    return replace(
        SignalRoomLivePolicy(),
        far_crop_personal_baseline_enabled=True,
        far_crop_relative_pose_enabled=True,
        personal_relative_confusion_enabled=True,
        direct_gallery_symmetric_yaw_enabled=True,
        gallery_posture_handoff_enabled=True,
        far_crop_uncalibrated_upward_enabled=True,
        far_crop_relative_screen_facing_yaw_max=0.100,
        far_crop_relative_lookaway_yaw_min=0.110,
        far_crop_relative_vertical_pitch_min=0.055,
    )


def confusion_specialist_policy() -> SignalRoomLivePolicy:
    """Return the opt-in person-relative policy with an authoritative confusion gate."""

    return replace(
        gallery_vnext_policy(),
        confusion_specialist_enabled=True,
    )


def resolve_signalroom_policy(
    policy_id: str | None,
) -> tuple[str, SignalRoomLivePolicy]:
    """Resolve the promoted default or an explicit rollback policy."""

    normalized = str(policy_id or DEFAULT_SIGNALROOM_POLICY_ID).strip().lower()
    if normalized == LIVE_V20_POLICY_ID:
        return LIVE_V20_POLICY_ID, SignalRoomLivePolicy()
    if normalized == GALLERY_VNEXT_POLICY_ID:
        return GALLERY_VNEXT_POLICY_ID, gallery_vnext_policy()
    if normalized == GALLERY_CONFUSION_SPECIALIST_POLICY_ID:
        return GALLERY_CONFUSION_SPECIALIST_POLICY_ID, confusion_specialist_policy()
    supported = ", ".join(sorted(SUPPORTED_SIGNALROOM_POLICY_IDS))
    raise ValueError(
        f"unsupported SignalRoom policy {policy_id!r}; choose one of: {supported}"
    )


__all__ = [
    "DEFAULT_SIGNALROOM_POLICY_ID",
    "GALLERY_CONFUSION_SPECIALIST_POLICY_ID",
    "GALLERY_VNEXT_POLICY_ID",
    "LIVE_V20_POLICY_ID",
    "SUPPORTED_SIGNALROOM_POLICY_IDS",
    "confusion_specialist_policy",
    "gallery_vnext_policy",
    "resolve_signalroom_policy",
]
