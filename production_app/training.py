"""Model creation and fitting."""

from __future__ import annotations

import time

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger
from production_app.preprocessing import build_preprocessor

logger = get_logger(__name__)


def build_model(max_iter: int, random_state: int) -> LogisticRegression:
    """Plain Logistic Regression with default regularisation (no tuning)."""
    return LogisticRegression(max_iter=max_iter, random_state=random_state)


def build_pipeline(
    feature_names: list[str], max_iter: int, random_state: int
) -> Pipeline:
    """Combine preprocessing and model so they are fitted and saved together."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_names)),
            ("model", build_model(max_iter=max_iter, random_state=random_state)),
        ]
    )


def train_pipeline(
    pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series
) -> Pipeline:
    """Fit the whole pipeline on the training split only."""
    logger.info("Training started on %d rows", len(X_train))
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    logger.info("Training finished in %.3f s", time.perf_counter() - start)
    return pipeline
