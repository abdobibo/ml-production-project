"""Dataset loading, inspection and the train/test split."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from production_app.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class Dataset:
    """Features, target and the human-readable class names."""

    features: pd.DataFrame
    target: pd.Series
    class_names: list[str]

    @property
    def feature_names(self) -> list[str]:
        """Column names, in the order the model expects them."""
        return list(self.features.columns)


@dataclass(frozen=True)
class DataSplit:
    """Train/test partitions produced by ``split_data``."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_dataset() -> Dataset:
    """Load Breast Cancer Wisconsin as pandas objects (0 = malignant, 1 = benign)."""
    raw = load_breast_cancer(as_frame=True)
    dataset = Dataset(
        features=raw.data,
        target=raw.target,
        class_names=[str(name) for name in raw.target_names],
    )
    logger.info(
        "Dataset loaded: %d rows, %d features, classes=%s",
        len(dataset.features),
        dataset.features.shape[1],
        dataset.class_names,
    )
    return dataset


def inspect_dataset(dataset: Dataset) -> dict[str, object]:
    """Log and return basic facts: shape, missing values and class distribution."""
    counts = dataset.target.value_counts().sort_index()
    distribution = {
        dataset.class_names[int(label)]: int(count) for label, count in counts.items()
    }
    summary: dict[str, object] = {
        "n_rows": len(dataset.features),
        "n_features": dataset.features.shape[1],
        "missing_values": int(dataset.features.isna().sum().sum()),
        "class_distribution": distribution,
    }
    logger.info(
        "Inspection: rows=%d features=%d missing=%d distribution=%s",
        summary["n_rows"],
        summary["n_features"],
        summary["missing_values"],
        distribution,
    )
    if summary["missing_values"]:
        logger.warning("Dataset contains %d missing values", summary["missing_values"])
    return summary


def split_data(dataset: Dataset, test_size: float, random_state: int) -> DataSplit:
    """Stratified train/test split, so both parts keep the original class ratio."""
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.features,
        dataset.target,
        test_size=test_size,
        stratify=dataset.target,
        random_state=random_state,
    )
    logger.info(
        "Split: train=%d test=%d (test_size=%.2f, random_state=%d)",
        len(X_train),
        len(X_test),
        test_size,
        random_state,
    )
    return DataSplit(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
