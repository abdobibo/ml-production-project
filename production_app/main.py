"""Workflow orchestration.

Each ``run_*`` function strings the other modules together; implementation
details live in those modules. The full flow is:

    load → inspect → split → preprocess + fit → evaluate → save → reload → predict
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

from production_app.config import Settings
from production_app.data import inspect_dataset, load_dataset, split_data
from production_app.evaluation import EvaluationResult, evaluate_pipeline
from production_app.logging_config import get_logger
from production_app.model_service import (
    ModelArtifact,
    Prediction,
    load_artifact,
    predict,
    read_input_file,
    save_artifact,
)
from production_app.training import build_pipeline, train_pipeline

logger = get_logger(__name__)


@dataclass(frozen=True)
class TrainingOutcome:
    """What a training run produced."""

    artifact: ModelArtifact
    metrics: EvaluationResult
    model_path: Path


def run_training(settings: Settings) -> TrainingOutcome:
    """Load data, train, evaluate on the test split and save the fitted pipeline."""
    logger.info("=== Training workflow (env=%s) ===", settings.app_env)
    dataset = load_dataset()
    inspect_dataset(dataset)
    split = split_data(dataset, settings.test_size, settings.random_state)

    pipeline = build_pipeline(
        dataset.feature_names,
        max_iter=settings.model_max_iter,
        random_state=settings.random_state,
    )
    train_pipeline(pipeline, split.X_train, split.y_train)
    metrics = evaluate_pipeline(
        pipeline, split.X_test, split.y_test, dataset.class_names
    )

    artifact = ModelArtifact(
        pipeline=pipeline,
        feature_names=dataset.feature_names,
        class_names=dataset.class_names,
        sklearn_version=sklearn.__version__,
    )
    save_artifact(artifact, settings.model_path)
    return TrainingOutcome(
        artifact=artifact, metrics=metrics, model_path=settings.model_path
    )


def run_prediction(settings: Settings, input_path: Path) -> list[Prediction]:
    """Load the saved pipeline and predict on rows from a JSON file."""
    logger.info("=== Prediction workflow (env=%s) ===", settings.app_env)
    rows: list[dict[str, Any]] = read_input_file(input_path)
    logger.info("Read %d row(s) from %s", len(rows), input_path)
    artifact = load_artifact(settings.model_path)
    return predict(artifact, rows)


def verify_reload(settings: Settings, trained: ModelArtifact) -> int:
    """Reload the saved artifact and confirm it reproduces the in-memory predictions.

    Returns the number of rows compared; raises ``AssertionError`` on any mismatch.
    """
    dataset = load_dataset()
    split = split_data(dataset, settings.test_size, settings.random_state)
    reloaded = load_artifact(settings.model_path)

    original = trained.pipeline.predict_proba(split.X_test)
    restored = reloaded.pipeline.predict_proba(split.X_test)
    if not np.array_equal(original, restored):
        raise AssertionError("Reloaded pipeline does not reproduce the predictions")
    logger.info(
        "Reload check passed: %d test predictions identical after save/load",
        len(split.X_test),
    )
    return len(split.X_test)


def run_full_workflow(settings: Settings, input_path: Path) -> list[Prediction]:
    """Train → save → reload (with equality check) → predict on new input."""
    outcome = run_training(settings)
    verify_reload(settings, outcome.artifact)
    return run_prediction(settings, input_path)
