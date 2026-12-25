"""Small filesystem helpers for local Windows-safe persistence."""

from __future__ import annotations

from pathlib import Path
from time import sleep


def replace_with_retry(
    source: Path,
    target: Path,
    *,
    attempts: int = 8,
    base_delay_seconds: float = 0.005,
) -> None:
    """Atomically replace a file despite brief Windows reader locks."""

    total_attempts = max(int(attempts), 1)
    delay = max(float(base_delay_seconds), 0.0)
    for attempt in range(total_attempts):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt + 1 >= total_attempts:
                raise
            sleep(delay * (attempt + 1))


__all__ = ["replace_with_retry"]
