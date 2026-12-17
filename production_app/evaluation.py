"""Classification metrics, computed and logged."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class EvaluationResult:
    """Test-set metrics. Precision/recall/F1 treat ``benign`` (label 1) as positive."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]
    report: str

    def as_dict(self) -> dict[str, object]:
        """Plain-dict view, e.g. for JSON output."""
        return asdict(self)


def compute_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> EvaluationResult:
    """Compute accuracy, precision, recall, F1, confusion matrix and full report."""
    return EvaluationResult(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred)),
        recall=float(recall_score(y_true, y_pred)),
        f1=float(f1_score(y_true, y_pred)),
        confusion_matrix=confusion_matrix(y_true, y_pred).tolist(),
        report=classification_report(
            y_true, y_pred, target_names=class_names, digits=4
        ),
    )


def log_metrics(result: EvaluationResult, class_names: list[str]) -> None:
    """Write every metric to the log in a readable form."""
    logger.info(
        "Evaluation: accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f",
        result.accuracy,
        result.precision,
        result.recall,
        result.f1,
    )
    logger.info(
        "Confusion matrix (rows=true, cols=pred, order=%s): %s",
        class_names,
        result.confusion_matrix,
    )
    logger.info("Classification report:\n%s", result.report)


def evaluate_pipeline(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    class_names: list[str],
) -> EvaluationResult:
    """Predict on the held-out test set, then compute and log the metrics."""
    result = compute_metrics(y_test, pipeline.predict(X_test), class_names)
    log_metrics(result, class_names)
    return result
