"""Pinned and integrity-checked OpenCV model downloads."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path


OPENCV_ZOO_COMMIT = "26cc381e4d2594bb9f47a26eb8fd96c94a13660d"
DEFAULT_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    f"{OPENCV_ZOO_COMMIT}/models/face_detection_yunet/face_detection_yunet_2026may.onnx"
)
DEFAULT_SHA256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"
DEFAULT_OUTPUT = "data_processed/opencv_models/face_detection_yunet_2026may.onnx"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(
    url: str,
    output: str | Path,
    expected_sha256: str = DEFAULT_SHA256,
    force: bool = False,
) -> dict[str, object]:
    """Download a model only when its SHA-256 matches the pinned artifact."""

    expected = str(expected_sha256).strip().lower()
    if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
        raise ValueError("expected_sha256 must be a 64-character hexadecimal digest.")
    target = Path(output)
    if target.exists() and target.stat().st_size > 0 and not force:
        digest = file_sha256(target)
        if digest != expected:
            raise RuntimeError(
                f"Existing YuNet model failed SHA-256 verification: expected {expected}, got {digest}."
            )
        return {
            "output": str(target),
            "downloaded": False,
            "size_bytes": target.stat().st_size,
            "sha256": digest,
        }
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    temporary.unlink(missing_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
        if temporary.stat().st_size < 100_000:
            raise RuntimeError(f"Downloaded YuNet model is unexpectedly small: {url}")
        digest = file_sha256(temporary)
        if digest != expected:
            raise RuntimeError(
                f"Downloaded YuNet model failed SHA-256 verification: expected {expected}, got {digest}."
            )
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return {
        "output": str(target),
        "downloaded": True,
        "size_bytes": target.stat().st_size,
        "sha256": digest,
    }
