"""Persist the fitted pipeline, load it back, and serve predictions.

Inference never retrains: ``predict`` only calls the loaded pipeline. The saved
artifact bundles the pipeline with the feature names and class names it was
trained with, so incoming data can be validated against the training schema.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger

logger = get_logger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """The saved pipeline does not exist yet (train first)."""


class InvalidInputError(ValueError):
    """Prediction input does not match the schema the model was trained on."""


@dataclass(frozen=True)
class ModelArtifact:
    """Everything needed for inference, saved as a single joblib file."""

    pipeline: Pipeline
    feature_names: list[str]
    class_names: list[str]
    sklearn_version: str


@dataclass(frozen=True)
class Prediction:
    """Structured result for one input row."""

    label: int
    class_name: str
    probabilities: dict[str, float]


# --------------------------------------------------------------- persistence --
def save_artifact(artifact: ModelArtifact, path: Path) -> Path:
    """Serialise the fitted pipeline plus metadata with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    logger.info("Model saved to %s (%.1f KB)", path, path.stat().st_size / 1024)
    return path


def load_artifact(path: Path) -> ModelArtifact:
    """Load a previously saved artifact; raise ``ModelNotFoundError`` if absent."""
    if not path.is_file():
        raise ModelNotFoundError(
            f"No trained model at {path}. Run `python run.py train` first."
        )
    artifact = joblib.load(path)
    if not isinstance(artifact, ModelArtifact):
        raise TypeError(f"{path} does not contain a ModelArtifact")
    if artifact.sklearn_version != sklearn.__version__:
        logger.warning(
            "Model trained with scikit-learn %s, running %s; retrain if results look off",
            artifact.sklearn_version,
            sklearn.__version__,
        )
    logger.info(
        "Model loaded from %s (%d features, classes=%s)",
        path,
        len(artifact.feature_names),
        artifact.class_names,
    )
    return artifact


# ------------------------------------------------------------------- input --
def read_input_file(path: Path) -> list[dict[str, Any]]:
    """Read prediction input: a JSON object (one row) or a list of objects."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise InvalidInputError(f"Input file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise InvalidInputError(f"Input file {path} is not valid JSON: {exc}") from exc
    rows = [payload] if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise InvalidInputError(
            "Input must be a JSON object or a list of objects keyed by feature name"
        )
    return rows


def validate_input(
    data: pd.DataFrame | list[dict[str, Any]], feature_names: list[str]
) -> pd.DataFrame:
    """Return a clean DataFrame in training column order, or raise ``InvalidInputError``."""
    frame = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if frame.empty:
        raise InvalidInputError("Prediction input is empty")

    missing = [name for name in feature_names if name not in frame.columns]
    unexpected = [name for name in frame.columns if name not in feature_names]
    if missing:
        raise InvalidInputError(f"Missing {len(missing)} feature(s): {missing}")
    if unexpected:
        raise InvalidInputError(f"Unexpected feature(s): {unexpected}")

    frame = frame[feature_names]
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    bad_cells = frame.notna() & numeric.isna()
    if bad_cells.any().any():
        bad_columns = list(frame.columns[bad_cells.any()])
        raise InvalidInputError(f"Non-numeric values in feature(s): {bad_columns}")
    if numeric.isna().any().any():
        raise InvalidInputError(
            f"Missing values in feature(s): {list(numeric.columns[numeric.isna().any()])}"
        )
    if not numeric.map(math.isfinite).all().all():
        raise InvalidInputError("Infinite values are not allowed")
    return numeric.astype(float)


# --------------------------------------------------------------- inference --
def predict(
    artifact: ModelArtifact, data: pd.DataFrame | list[dict[str, Any]]
) -> list[Prediction]:
    """Validate input and predict with the loaded pipeline (no retraining)."""
    features = validate_input(data, artifact.feature_names)
    labels = artifact.pipeline.predict(features)
    probabilities = artifact.pipeline.predict_proba(features)
    results = [
        Prediction(
            label=int(label),
            class_name=artifact.class_names[int(label)],
            probabilities={
                name: round(float(p), 4)
                for name, p in zip(artifact.class_names, row_proba, strict=True)
            },
        )
        for label, row_proba in zip(labels, probabilities, strict=True)
    ]
    logger.info(
        "Predicted %d row(s): %s",
        len(results),
        [r.class_name for r in results],
    )
    return results


def predictions_to_dicts(predictions: list[Prediction]) -> list[dict[str, Any]]:
    """JSON-friendly representation of predictions."""
    return [asdict(p) for p in predictions]
