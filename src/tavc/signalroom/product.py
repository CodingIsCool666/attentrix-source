"""ATTENTRIX product identity, modes, and privacy-safe capability metadata."""

from __future__ import annotations

import os
from collections.abc import Mapping


ATTENTRIX_PRODUCT_NAME = "ATTENTRIX"
ATTENTRIX_PRODUCT_VERSION = "0.2.0-beta.7"
ATTENTRIX_PUBLISHED_VERSION: str | None = "0.2.0-beta.6"
ATTENTRIX_PRODUCTION_POLICY_ID = "gallery_person_relative_v1"
ATTENTRIX_PRODUCTION_COMPUTE_PROFILE = "primary_hand_1440_q82"
PRODUCT_MODE_ENV = "TAVC_ATTENTRIX_PRODUCT_MODE"
LEGACY_PRODUCT_MODE_ENV = "TAVC_SIGNALROOM_PRODUCT_MODE"
POLICY_ENV = "TAVC_ATTENTRIX_POLICY"
LEGACY_POLICY_ENV = "TAVC_SIGNALROOM_POLICY"
COMPUTE_PROFILE_ENV = "TAVC_ATTENTRIX_COMPUTE_PROFILE"
LEGACY_COMPUTE_PROFILE_ENV = "TAVC_SIGNALROOM_COMPUTE_PROFILE"
SESSION_ROOT_ENV = "TAVC_ATTENTRIX_SESSION_ROOT"
LEGACY_SESSION_ROOT_ENV = "TAVC_SIGNALROOM_SESSION_ROOT"
RUNTIME_DIR_ENV = "ATTENTRIX_RUNTIME_DIR"
LEGACY_RUNTIME_DIR_ENV = "SIGNALROOM_RUNTIME_DIR"
PRODUCTION_MODE = "production"
RESEARCH_MODE = "research"
SUPPORTED_PRODUCT_MODES = frozenset({PRODUCTION_MODE, RESEARCH_MODE})

# Compatibility aliases keep older local scripts and frozen research artifacts
# readable. New code and all user-facing surfaces use the ATTENTRIX constants.
SIGNALROOM_PRODUCT_VERSION = ATTENTRIX_PRODUCT_VERSION
SIGNALROOM_PUBLISHED_VERSION = ATTENTRIX_PUBLISHED_VERSION
SIGNALROOM_PRODUCTION_POLICY_ID = ATTENTRIX_PRODUCTION_POLICY_ID
SIGNALROOM_PRODUCTION_COMPUTE_PROFILE = ATTENTRIX_PRODUCTION_COMPUTE_PROFILE


def resolve_product_mode(
    value: str | None = None,
    environ: Mapping[str, str] | None = None,
    *,
    default: str = RESEARCH_MODE,
) -> str:
    """Resolve an explicit mode or the environment-backed development default."""

    environment = os.environ if environ is None else environ
    configured = environment.get(PRODUCT_MODE_ENV)
    if configured is None:
        configured = environment.get(LEGACY_PRODUCT_MODE_ENV, default)
    normalized = str(value or configured).strip().lower()
    if normalized not in SUPPORTED_PRODUCT_MODES:
        raise ValueError(f"{PRODUCT_MODE_ENV} must be production or research.")
    return normalized


def product_features(mode: str) -> dict[str, bool]:
    """Return stable public capability flags for one application mode."""

    normalized = resolve_product_mode(mode, {})
    is_research = normalized == RESEARCH_MODE
    return {
        "local_inference": True,
        "audio_capture": True,
        "replay_audio_capture": True,
        "microphone_capture": True,
        "audio_analysis": False,
        "review_recording": True,
        "recording_analysis": True,
        "session_replay": True,
        "research_controls": is_research,
        "eye_gaze": False,
    }


def public_runtime_status(runtime: Mapping[str, object]) -> dict[str, object]:
    """Remove local filesystem and checksum details from the health response."""

    raw_assets = runtime.get("assets")
    assets: dict[str, object] = {}
    if isinstance(raw_assets, Mapping):
        for name, raw_details in raw_assets.items():
            details = raw_details if isinstance(raw_details, Mapping) else {}
            assets[str(name)] = {
                key: details[key]
                for key in ("name", "ready", "status", "size_bytes")
                if key in details
            }
    dependencies = runtime.get("dependencies")
    dependency_status = (
        dict(dependencies) if isinstance(dependencies, Mapping) else {}
    )
    issues = [
        f"asset: {name} ({details.get('status', 'unavailable')})"
        for name, details in assets.items()
        if not bool(details.get("ready"))
    ]
    issues.extend(
        f"dependency: {name}"
        for name, available in dependency_status.items()
        if not bool(available)
    )
    return {
        "ready": bool(runtime.get("ready")),
        "assets": assets,
        "dependencies": dependency_status,
        "issues": issues,
    }


__all__ = [
    "ATTENTRIX_PRODUCT_NAME",
    "ATTENTRIX_PRODUCT_VERSION",
    "ATTENTRIX_PUBLISHED_VERSION",
    "ATTENTRIX_PRODUCTION_COMPUTE_PROFILE",
    "ATTENTRIX_PRODUCTION_POLICY_ID",
    "COMPUTE_PROFILE_ENV",
    "LEGACY_COMPUTE_PROFILE_ENV",
    "LEGACY_POLICY_ENV",
    "LEGACY_PRODUCT_MODE_ENV",
    "LEGACY_RUNTIME_DIR_ENV",
    "LEGACY_SESSION_ROOT_ENV",
    "POLICY_ENV",
    "PRODUCT_MODE_ENV",
    "PRODUCTION_MODE",
    "RESEARCH_MODE",
    "RUNTIME_DIR_ENV",
    "SESSION_ROOT_ENV",
    "SIGNALROOM_PRODUCTION_COMPUTE_PROFILE",
    "SIGNALROOM_PRODUCTION_POLICY_ID",
    "SIGNALROOM_PRODUCT_VERSION",
    "SIGNALROOM_PUBLISHED_VERSION",
    "SUPPORTED_PRODUCT_MODES",
    "product_features",
    "public_runtime_status",
    "resolve_product_mode",
]
