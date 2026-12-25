"""Pinned and integrity-checked MediaPipe task model downloads."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path


FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
FACE_LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_LANDMARKER_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(
    url: str,
    output: str | Path,
    expected_sha256: str,
    force: bool = False,
) -> dict[str, object]:
    """Download a MediaPipe task only when it matches the pinned digest."""

    expected = str(expected_sha256).strip().lower()
    if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
        raise ValueError("expected_sha256 must be a 64-character hexadecimal digest.")
    target = Path(output)
    if target.exists() and target.stat().st_size > 0 and not force:
        digest = file_sha256(target)
        if digest != expected:
            raise RuntimeError(
                f"Existing MediaPipe model failed SHA-256 verification: expected {expected}, got {digest}."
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
        if temporary.stat().st_size < 1_000_000:
            raise RuntimeError(f"Downloaded MediaPipe model is unexpectedly small: {url}")
        digest = file_sha256(temporary)
        if digest != expected:
            raise RuntimeError(
                f"Downloaded MediaPipe model failed SHA-256 verification: expected {expected}, got {digest}."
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
