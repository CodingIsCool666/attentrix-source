"""Clone-safe paths and integrity checks for the ATTENTRIX inference runtime."""

from __future__ import annotations

import hashlib
import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from tavc.media.mediapipe_models import (
    FACE_LANDMARKER_SHA256,
    FACE_LANDMARKER_URL,
    HAND_LANDMARKER_SHA256,
    HAND_LANDMARKER_URL,
    download_model as download_mediapipe_model,
)
from tavc.media.opencv_models import (
    DEFAULT_SHA256 as YUNET_SHA256,
    DEFAULT_URL as YUNET_URL,
    download_model as download_yunet_model,
)
from tavc.signalroom.product import LEGACY_RUNTIME_DIR_ENV, RUNTIME_DIR_ENV


LOCKED_CALIBRATOR_SHA256 = "c31a80383980d3ebf6f3ea468d9549cd590788664e02a6bd6529131086885705"
PACKAGE_DIR = Path(__file__).resolve().parent
BUNDLED_CALIBRATOR_PATH = PACKAGE_DIR / "assets" / "classroom_feedback_calibrator_v1.joblib"


def _find_project_root() -> Path:
    configured = os.environ.get("TAVC_PROJECT_ROOT", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    candidates = [Path.cwd().resolve(), *Path(__file__).resolve().parents]
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return (Path.home() / ".attentrix").resolve()


PROJECT_ROOT = _find_project_root()
RUNTIME_DATA_ROOT = Path(
    os.environ.get(
        RUNTIME_DIR_ENV,
        os.environ.get(LEGACY_RUNTIME_DIR_ENV, str(PROJECT_ROOT / "data_processed")),
    )
).expanduser().resolve()
FACE_LANDMARKER_PATH = RUNTIME_DATA_ROOT / "mediapipe_models" / "face_landmarker.task"
HAND_LANDMARKER_PATH = RUNTIME_DATA_ROOT / "mediapipe_models" / "hand_landmarker.task"
YUNET_PATH = RUNTIME_DATA_ROOT / "opencv_models" / "face_detection_yunet_2026may.onnx"
RUNTIME_DEPENDENCIES = (
    "cv2",
    "fastapi",
    "joblib",
    "mediapipe",
    "narwhals.stable.v2",
    "numpy",
    "PIL",
    "sklearn",
    "uvicorn",
)


def _dependency_available(name: str) -> bool:
    """Return whether a top-level or nested runtime module can be resolved."""

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


@dataclass(frozen=True)
class RuntimeAssetSpec:
    """Expected local file used by the production inference path."""

    name: str
    path: Path
    min_size_bytes: int
    sha256: str


def default_asset_specs() -> tuple[RuntimeAssetSpec, ...]:
    return (
        RuntimeAssetSpec("classroom_calibrator", BUNDLED_CALIBRATOR_PATH, 1_000_000, LOCKED_CALIBRATOR_SHA256),
        RuntimeAssetSpec("face_landmarker", FACE_LANDMARKER_PATH, 1_000_000, FACE_LANDMARKER_SHA256),
        RuntimeAssetSpec("hand_landmarker", HAND_LANDMARKER_PATH, 1_000_000, HAND_LANDMARKER_SHA256),
        RuntimeAssetSpec("opencv_yunet", YUNET_PATH, 100_000, YUNET_SHA256),
    )


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_asset(spec: RuntimeAssetSpec) -> dict[str, object]:
    path = Path(spec.path)
    result: dict[str, object] = {
        "name": spec.name,
        "path": str(path),
        "ready": False,
        "status": "missing",
        "size_bytes": 0,
    }
    if not path.is_file():
        return result
    size = path.stat().st_size
    result["size_bytes"] = size
    if size < int(spec.min_size_bytes):
        result["status"] = "too_small"
        return result
    digest = file_sha256(path)
    result["sha256"] = digest
    if spec.sha256 and digest.lower() != spec.sha256.lower():
        result["status"] = "checksum_mismatch"
        return result
    result.update({"ready": True, "status": "ready"})
    return result


def runtime_asset_status(
    specs: Iterable[RuntimeAssetSpec] | None = None,
    dependencies: Iterable[str] = RUNTIME_DEPENDENCIES,
) -> dict[str, object]:
    selected_specs = tuple(specs or default_asset_specs())
    assets = {spec.name: inspect_asset(spec) for spec in selected_specs}
    dependency_status = {
        name: _dependency_available(name)
        for name in dependencies
    }
    issues = [
        f"{name}: {details['status']} ({details['path']})"
        for name, details in assets.items()
        if not bool(details["ready"])
    ]
    issues.extend(f"dependency: {name}" for name, available in dependency_status.items() if not available)
    return {
        "ready": not issues,
        "project_root": str(PROJECT_ROOT),
        "runtime_data_root": str(RUNTIME_DATA_ROOT),
        "assets": assets,
        "dependencies": dependency_status,
        "issues": issues,
    }


def ensure_runtime_assets(download_missing: bool = True, force: bool = False) -> dict[str, object]:
    """Install public assets and reject any incomplete or mismatched runtime."""

    if download_missing:
        face = inspect_asset(default_asset_specs()[1])
        if not face["ready"]:
            download_mediapipe_model(
                FACE_LANDMARKER_URL,
                FACE_LANDMARKER_PATH,
                FACE_LANDMARKER_SHA256,
                force=force or FACE_LANDMARKER_PATH.exists(),
            )
        hand = inspect_asset(default_asset_specs()[2])
        if not hand["ready"]:
            download_mediapipe_model(
                HAND_LANDMARKER_URL,
                HAND_LANDMARKER_PATH,
                HAND_LANDMARKER_SHA256,
                force=force or HAND_LANDMARKER_PATH.exists(),
            )
        yunet = inspect_asset(default_asset_specs()[3])
        if not yunet["ready"]:
            download_yunet_model(
                YUNET_URL,
                YUNET_PATH,
                expected_sha256=YUNET_SHA256,
                force=force or YUNET_PATH.exists(),
            )

    status = runtime_asset_status()
    if not status["ready"]:
        details = "\n".join(f"- {issue}" for issue in status["issues"])
        raise RuntimeError(
            "ATTENTRIX cannot start with a reduced inference pipeline.\n"
            f"{details}\n"
            'Install dependencies with `python -m pip install -e ".[attentrix]"`, then run '
            "`python scripts/setup_attentrix.py`."
        )
    return status
