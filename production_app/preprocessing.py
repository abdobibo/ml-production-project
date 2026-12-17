"""Reusable preprocessing definition.

This module only *builds* an unfitted transformer. Fitting happens inside the
training Pipeline on the training split, so the scaler never sees test data
(no leakage), and the exact same fitted transformation is reused at inference.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler


def build_preprocessor(numeric_features: list[str]) -> ColumnTransformer:
    """Standardise the given numeric columns; drop any column not listed."""
    if not numeric_features:
        raise ValueError("numeric_features must not be empty")
    return ColumnTransformer(
        transformers=[("scale", StandardScaler(), numeric_features)],
        remainder="drop",
    )
