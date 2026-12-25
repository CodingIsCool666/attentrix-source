"""Probability calibration utilities."""

from __future__ import annotations

import math
from typing import Sequence


def normalize_probabilities(probabilities: Sequence[Sequence[float]], eps: float = 1e-12):
    """Return a row-normalized probability matrix."""
    import numpy as np

    probs = np.asarray(probabilities, dtype="float64")
    if probs.ndim != 2:
        raise ValueError("Expected a 2D probability matrix.")
    probs = np.clip(probs, eps, 1.0)
    return probs / probs.sum(axis=1, keepdims=True)


def temperature_scale_probabilities(probabilities: Sequence[Sequence[float]], temperature: float):
    """Apply temperature scaling to probabilities via log-probabilities.

    Using log-probabilities is equivalent to logit temperature scaling up to an
    additive constant, so it preserves the argmax class while softening or
    sharpening confidence values.
    """
    import numpy as np

    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    probs = normalize_probabilities(probabilities)
    scaled_logits = np.log(probs) / float(temperature)
    scaled_logits = scaled_logits - scaled_logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(scaled_logits)
    return exp_logits / exp_logits.sum(axis=1, keepdims=True)


def negative_log_likelihood(probabilities: Sequence[Sequence[float]], labels: Sequence[int], eps: float = 1e-12) -> float:
    """Mean negative log likelihood for class probabilities."""
    import numpy as np

    probs = normalize_probabilities(probabilities, eps=eps)
    y = np.asarray(labels, dtype="int64")
    if len(y) != probs.shape[0]:
        raise ValueError("labels and probabilities must have the same number of rows.")
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], eps, 1.0)).mean())


def brier_score(probabilities: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """Multi-class Brier score."""
    import numpy as np

    probs = normalize_probabilities(probabilities)
    y = np.asarray(labels, dtype="int64")
    if len(y) != probs.shape[0]:
        raise ValueError("labels and probabilities must have the same number of rows.")
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def expected_calibration_error(
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[int],
    bins: int = 15,
) -> float:
    """Expected calibration error over max-confidence bins."""
    import numpy as np

    if bins <= 0:
        raise ValueError("bins must be positive.")
    probs = normalize_probabilities(probabilities)
    y = np.asarray(labels, dtype="int64")
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == y).astype("float64")
    ece = 0.0
    for bin_index in range(bins):
        low = bin_index / bins
        high = (bin_index + 1) / bins
        if bin_index == bins - 1:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence >= low) & (confidence < high)
        if not mask.any():
            continue
        bin_accuracy = float(correct[mask].mean())
        bin_confidence = float(confidence[mask].mean())
        ece += float(mask.mean()) * abs(bin_accuracy - bin_confidence)
    return float(ece)


def calibration_summary(probabilities: Sequence[Sequence[float]], labels: Sequence[int], bins: int = 15) -> dict[str, float]:
    """Return common calibration and confidence metrics."""
    import numpy as np

    probs = normalize_probabilities(probabilities)
    y = np.asarray(labels, dtype="int64")
    predictions = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    return {
        "rows": float(len(y)),
        "accuracy": float((predictions == y).mean()),
        "avg_confidence": float(confidence.mean()),
        "nll": negative_log_likelihood(probs, y),
        "brier": brier_score(probs, y),
        "ece": expected_calibration_error(probs, y, bins=bins),
    }


def fit_temperature_by_nll(
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[int],
    min_temperature: float = 0.2,
    max_temperature: float = 50.0,
    grid_size: int = 500,
) -> tuple[float, float]:
    """Select a scalar temperature by validation NLL."""
    import numpy as np

    if min_temperature <= 0 or max_temperature <= 0:
        raise ValueError("temperature bounds must be positive.")
    if min_temperature >= max_temperature:
        raise ValueError("min_temperature must be less than max_temperature.")
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2.")
    log_min = math.log(min_temperature)
    log_max = math.log(max_temperature)
    temperatures = np.exp(np.linspace(log_min, log_max, grid_size))
    best_temperature = float(temperatures[0])
    best_nll = float("inf")
    for temperature in temperatures:
        scaled = temperature_scale_probabilities(probabilities, float(temperature))
        nll = negative_log_likelihood(scaled, labels)
        if nll < best_nll:
            best_temperature = float(temperature)
            best_nll = float(nll)
    return best_temperature, best_nll
