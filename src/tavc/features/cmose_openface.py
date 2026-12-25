"""OpenFace feature summarization for CMOSE."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence


OPENFACE_BASE_COLUMNS = [
    "confidence",
    "success",
    "gaze_0_x",
    "gaze_0_y",
    "gaze_0_z",
    "gaze_1_x",
    "gaze_1_y",
    "gaze_1_z",
    "gaze_angle_x",
    "gaze_angle_y",
    "pose_Tx",
    "pose_Ty",
    "pose_Tz",
    "pose_Rx",
    "pose_Ry",
    "pose_Rz",
]

OPENFACE_AU_COLUMNS = [
    "AU01_r",
    "AU02_r",
    "AU04_r",
    "AU05_r",
    "AU06_r",
    "AU07_r",
    "AU09_r",
    "AU10_r",
    "AU12_r",
    "AU14_r",
    "AU15_r",
    "AU17_r",
    "AU20_r",
    "AU23_r",
    "AU25_r",
    "AU26_r",
    "AU45_r",
    "AU01_c",
    "AU02_c",
    "AU04_c",
    "AU05_c",
    "AU06_c",
    "AU07_c",
    "AU09_c",
    "AU10_c",
    "AU12_c",
    "AU14_c",
    "AU15_c",
    "AU17_c",
    "AU20_c",
    "AU23_c",
    "AU25_c",
    "AU26_c",
    "AU28_c",
    "AU45_c",
]

OPENFACE_SUMMARY_COLUMNS = OPENFACE_BASE_COLUMNS + OPENFACE_AU_COLUMNS
OPENFACE_STATS = ["mean", "std", "min", "max", "delta"]
OPENFACE_SEQUENCE_COLUMNS = OPENFACE_SUMMARY_COLUMNS


def selected_openface_columns(header: Sequence[str]) -> list[str]:
    """Return available high-level OpenFace columns to summarize."""
    available = {column.strip(): column for column in header}
    return [available[column] for column in OPENFACE_SUMMARY_COLUMNS if column in available]


def selected_openface_sequence_columns(header: Sequence[str], columns: Sequence[str] = OPENFACE_SEQUENCE_COLUMNS) -> list[str]:
    """Return available OpenFace columns for fixed-length temporal features."""
    available = {column.strip(): column for column in header}
    return [available[column] for column in columns if column in available]


def openface_feature_names(columns: Sequence[str] = OPENFACE_SUMMARY_COLUMNS) -> list[str]:
    """Return stable summary feature names for a list of OpenFace columns."""
    names = ["frame_count", "duration_seconds", "valid_frame_count", "success_rate"]
    for column in columns:
        for stat in OPENFACE_STATS:
            names.append(f"openface_{column}_{stat}")
    return names


def empty_openface_summary(columns: Sequence[str] = OPENFACE_SUMMARY_COLUMNS) -> dict[str, float]:
    """Return a zero-filled OpenFace summary with the stable schema."""
    return {name: 0.0 for name in openface_feature_names(columns)}


def summarize_openface_csv(path: str | Path, columns: Sequence[str] = OPENFACE_SUMMARY_COLUMNS) -> dict[str, float]:
    """Summarize one OpenFace CSV into clip-level behavior features."""
    import pandas as pd

    csv_path = Path(path)
    if not csv_path.exists():
        summary = empty_openface_summary(columns)
        summary["openface_missing"] = 1.0
        return summary

    header = list(pd.read_csv(csv_path, nrows=0).columns)
    usecols = ["timestamp", *selected_openface_columns(header)]
    usecols = [column for column in dict.fromkeys(usecols) if column in header]
    if not usecols:
        summary = empty_openface_summary(columns)
        summary["openface_missing"] = 1.0
        return summary

    frame = pd.read_csv(csv_path, usecols=usecols)
    summary = empty_openface_summary(columns)
    summary["openface_missing"] = 0.0
    summary["frame_count"] = float(len(frame))
    if "timestamp" in frame and len(frame):
        timestamps = pd.to_numeric(frame["timestamp"], errors="coerce").dropna()
        if len(timestamps):
            summary["duration_seconds"] = float(timestamps.max() - timestamps.min())

    success = _finite_values(frame["success"]) if "success" in frame else []
    if success:
        summary["valid_frame_count"] = float(sum(1.0 for value in success if value >= 0.5))
        summary["success_rate"] = float(summary["valid_frame_count"] / len(success))

    for column in columns:
        if column not in frame:
            continue
        values = _finite_values(frame[column])
        prefix = f"openface_{column}"
        if not values:
            continue
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        summary[f"{prefix}_mean"] = float(mean)
        summary[f"{prefix}_std"] = float(math.sqrt(max(variance, 0.0)))
        summary[f"{prefix}_min"] = float(min(values))
        summary[f"{prefix}_max"] = float(max(values))
        summary[f"{prefix}_delta"] = float(values[-1] - values[0])
    return summary


def load_openface_sequence(
    path: str | Path,
    sequence_length: int = 32,
    columns: Sequence[str] = OPENFACE_SEQUENCE_COLUMNS,
) -> tuple["object", dict[str, float]]:
    """Load one OpenFace CSV as an evenly sampled fixed-length sequence.

    The returned array has shape `(sequence_length, len(columns))`. Missing
    columns/files are zero-filled so callers can batch clips safely.
    """
    import numpy as np
    import pandas as pd

    csv_path = Path(path)
    metadata = {
        "openface_missing": 0.0,
        "frame_count": 0.0,
        "valid_frame_count": 0.0,
        "success_rate": 0.0,
    }
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive.")
    if not csv_path.exists():
        metadata["openface_missing"] = 1.0
        return np.zeros((sequence_length, len(columns)), dtype="float32"), metadata

    header = list(pd.read_csv(csv_path, nrows=0).columns)
    available_columns = selected_openface_sequence_columns(header, columns)
    read_columns = [column for column in dict.fromkeys([*available_columns, "success"]) if column in header]
    if not read_columns:
        metadata["openface_missing"] = 1.0
        return np.zeros((sequence_length, len(columns)), dtype="float32"), metadata

    frame = pd.read_csv(csv_path, usecols=read_columns)
    metadata["frame_count"] = float(len(frame))
    if "success" in frame:
        success = _finite_values(frame["success"])
        if success:
            metadata["valid_frame_count"] = float(sum(1.0 for value in success if value >= 0.5))
            metadata["success_rate"] = float(metadata["valid_frame_count"] / len(success))

    if len(frame) == 0:
        return np.zeros((sequence_length, len(columns)), dtype="float32"), metadata

    indices = np.linspace(0, len(frame) - 1, sequence_length).round().astype("int64")
    sampled = frame.iloc[indices]
    output = np.zeros((sequence_length, len(columns)), dtype="float32")
    for column_index, column in enumerate(columns):
        if column not in sampled:
            continue
        values = pd.to_numeric(sampled[column], errors="coerce").replace([float("inf"), float("-inf")], 0.0)
        output[:, column_index] = values.fillna(0.0).to_numpy(dtype="float32")
    return output, metadata


def _finite_values(series) -> list[float]:
    import pandas as pd

    numeric = pd.to_numeric(series, errors="coerce")
    return [float(value) for value in numeric.dropna().tolist() if math.isfinite(float(value))]
