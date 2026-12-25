"""Small, optional confusion classifier for SignalRoom gallery faces."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import exp
from pathlib import Path
from typing import Mapping, Protocol, Sequence


CONFUSION_SPECIALIST_SCHEMA = "signalroom_confusion_specialist_v1"
DEFAULT_CONFUSION_SPECIALIST_PATH = (
    Path(__file__).resolve().parent / "assets" / "confusion_specialist_v1.json"
)

_BASE_FEATURES = (
    "prob_0",
    "prob_1",
    "prob_2",
    "prob_3",
    "calibrator_prob_low_re_engage",
    "calibrator_prob_confused",
    "calibrator_prob_engaged",
    "calibrator_prob_highly_engaged",
    "heuristic_forwardness",
    "heuristic_stability",
    "heuristic_visual_quality",
    "heuristic_smile",
    "heuristic_frown",
    "heuristic_brow_down",
    "heuristic_eye_squint",
    "heuristic_eye_closed",
    "heuristic_mouth_open",
    "heuristic_expression",
    "heuristic_pose_motion",
    "heuristic_head_pitch",
    "heuristic_head_yaw",
    "heuristic_head_tilt",
    "detection_rate",
    "group_current_faces",
    "brightness",
    "sharpness",
    "face_area_ratio",
)

CONFUSION_SPECIALIST_FEATURES = (
    *_BASE_FEATURES,
    "confusion_minus_low",
    "confusion_minus_following",
    "visual_following",
    "expression_tension",
    "pose_magnitude",
)


class ConfusionSpecialistProtocol(Protocol):
    """Runtime surface used by the SignalRoom policy layer."""

    model_id: str
    threshold: float

    def score(self, person: Mapping[str, object]) -> float: ...


@dataclass(frozen=True)
class _LinearProbabilityModel:
    means: tuple[float, ...]
    scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float

    def predict_proba(self, rows: Sequence[Sequence[float]]) -> list[list[float]]:
        output: list[list[float]] = []
        for row in rows:
            if len(row) != len(self.coefficients):
                raise ValueError("confusion specialist feature length is invalid")
            logit = self.intercept + sum(
                coefficient * ((float(value) - mean) / scale)
                for value, mean, scale, coefficient in zip(
                    row,
                    self.means,
                    self.scales,
                    self.coefficients,
                    strict=True,
                )
            )
            probability = (
                1.0 / (1.0 + exp(-logit))
                if logit >= 0.0
                else exp(logit) / (1.0 + exp(logit))
            )
            output.append([1.0 - probability, probability])
        return output


def _numeric(row: Mapping[str, object], name: str) -> float:
    try:
        return float(row.get(name, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _face_area(row: Mapping[str, object]) -> float:
    explicit = _numeric(row, "face_area_ratio")
    if explicit > 0.0:
        return explicit
    width = max(_numeric(row, "bbox_right") - _numeric(row, "bbox_left"), 0.0)
    height = max(_numeric(row, "bbox_bottom") - _numeric(row, "bbox_top"), 0.0)
    return width * height


def confusion_specialist_feature_mapping(
    person: Mapping[str, object],
) -> dict[str, float]:
    """Return the stable raw and derived feature mapping for one observation."""

    values = {name: _numeric(person, name) for name in _BASE_FEATURES}
    values["face_area_ratio"] = _face_area(person)
    confusion = values["calibrator_prob_confused"]
    low = values["calibrator_prob_low_re_engage"]
    following = max(
        values["calibrator_prob_engaged"],
        values["calibrator_prob_highly_engaged"],
    )
    values.update(
        {
            "confusion_minus_low": confusion - low,
            "confusion_minus_following": confusion - following,
            "visual_following": values["prob_2"] + values["prob_3"],
            "expression_tension": max(
                values["heuristic_frown"],
                values["heuristic_brow_down"],
                values["heuristic_eye_squint"] * values["heuristic_eye_closed"],
            ),
            "pose_magnitude": max(
                abs(values["heuristic_head_pitch"]),
                abs(values["heuristic_head_yaw"]),
            ),
        }
    )
    return values


def confusion_specialist_features(
    person: Mapping[str, object],
    feature_names: Sequence[str] = CONFUSION_SPECIALIST_FEATURES,
) -> list[float]:
    """Return one ordered model row, filling unavailable observations with zero."""

    values = confusion_specialist_feature_mapping(person)
    return [float(values.get(name, 0.0)) for name in feature_names]


@dataclass(frozen=True)
class ConfusionSpecialist:
    """Validated sklearn-compatible confusion scorer."""

    model: object
    threshold: float
    model_id: str
    feature_names: tuple[str, ...] = CONFUSION_SPECIALIST_FEATURES
    positive_class_index: int = 1

    @classmethod
    def from_bundle(cls, bundle: Mapping[str, object]) -> "ConfusionSpecialist":
        schema = str(bundle.get("schema_version", ""))
        if schema != CONFUSION_SPECIALIST_SCHEMA:
            raise ValueError(
                f"unsupported confusion specialist schema {schema!r}"
            )
        feature_names = tuple(str(value) for value in bundle.get("feature_names", ()))
        if feature_names != CONFUSION_SPECIALIST_FEATURES:
            raise ValueError("confusion specialist feature schema does not match runtime")
        model = bundle.get("model")
        if model is None and all(
            name in bundle
            for name in ("scaler_mean", "scaler_scale", "coefficients", "intercept")
        ):
            means = tuple(float(value) for value in bundle["scaler_mean"])  # type: ignore[index]
            scales = tuple(float(value) for value in bundle["scaler_scale"])  # type: ignore[index]
            coefficients = tuple(float(value) for value in bundle["coefficients"])  # type: ignore[index]
            if not (
                len(means)
                == len(scales)
                == len(coefficients)
                == len(feature_names)
            ):
                raise ValueError("confusion specialist linear parameter length is invalid")
            if any(scale <= 0.0 for scale in scales):
                raise ValueError("confusion specialist scaler values must be positive")
            model = _LinearProbabilityModel(
                means=means,
                scales=scales,
                coefficients=coefficients,
                intercept=float(bundle["intercept"]),
            )
        if model is None or not callable(getattr(model, "predict_proba", None)):
            raise ValueError("confusion specialist model must provide predict_proba")
        threshold = float(bundle.get("threshold", -1.0))
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("confusion specialist threshold must be between 0 and 1")
        model_id = str(bundle.get("model_id", "")).strip()
        if not model_id:
            raise ValueError("confusion specialist model_id must not be empty")
        positive_class_index = int(bundle.get("positive_class_index", 1))
        if positive_class_index < 0:
            raise ValueError("confusion specialist positive_class_index is invalid")
        return cls(
            model=model,
            threshold=threshold,
            model_id=model_id,
            feature_names=feature_names,
            positive_class_index=positive_class_index,
        )

    def score(self, person: Mapping[str, object]) -> float:
        probabilities = self.model.predict_proba(
            [confusion_specialist_features(person, self.feature_names)]
        )
        return float(probabilities[0][self.positive_class_index])


def load_confusion_specialist(
    path: str | Path = DEFAULT_CONFUSION_SPECIALIST_PATH,
) -> ConfusionSpecialist:
    """Load and validate the opt-in specialist artifact."""

    artifact = Path(path)
    if not artifact.is_file():
        raise FileNotFoundError(
            f"SignalRoom confusion specialist is missing: {artifact}"
        )
    if artifact.suffix.lower() == ".json":
        bundle = json.loads(artifact.read_text(encoding="utf-8"))
    else:
        import joblib

        bundle = joblib.load(artifact)
    if not isinstance(bundle, Mapping):
        raise ValueError("confusion specialist artifact must contain a mapping")
    return ConfusionSpecialist.from_bundle(bundle)


__all__ = [
    "CONFUSION_SPECIALIST_FEATURES",
    "CONFUSION_SPECIALIST_SCHEMA",
    "ConfusionSpecialist",
    "ConfusionSpecialistProtocol",
    "DEFAULT_CONFUSION_SPECIALIST_PATH",
    "confusion_specialist_feature_mapping",
    "confusion_specialist_features",
    "load_confusion_specialist",
]
