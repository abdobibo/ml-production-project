"""Pydantic request and response models for the prediction API.

The request model mirrors the 30 training features exactly: JSON keys are the
original names (e.g. ``"mean radius"``) via ``alias``, while Python attributes
are valid identifiers (``mean_radius``). Every value must be a finite JSON number;
strings, ``null``, ``NaN`` and ``Infinity`` are rejected with HTTP 422.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    """One observation: all 30 Breast Cancer Wisconsin features."""

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",  # unknown keys (typos, wrong feature names) -> 422
    )

    mean_radius: float = Field(
        ...,
        alias="mean radius",
        allow_inf_nan=False,
        strict=True,
        description="mean radius (finite number).",
        examples=[19.55],
    )
    mean_texture: float = Field(
        ...,
        alias="mean texture",
        allow_inf_nan=False,
        strict=True,
        description="mean texture (finite number).",
        examples=[28.77],
    )
    mean_perimeter: float = Field(
        ...,
        alias="mean perimeter",
        allow_inf_nan=False,
        strict=True,
        description="mean perimeter (finite number).",
        examples=[133.6],
    )
    mean_area: float = Field(
        ...,
        alias="mean area",
        allow_inf_nan=False,
        strict=True,
        description="mean area (finite number).",
        examples=[1207.0],
    )
    mean_smoothness: float = Field(
        ...,
        alias="mean smoothness",
        allow_inf_nan=False,
        strict=True,
        description="mean smoothness (finite number).",
        examples=[0.0926],
    )
    mean_compactness: float = Field(
        ...,
        alias="mean compactness",
        allow_inf_nan=False,
        strict=True,
        description="mean compactness (finite number).",
        examples=[0.2063],
    )
    mean_concavity: float = Field(
        ...,
        alias="mean concavity",
        allow_inf_nan=False,
        strict=True,
        description="mean concavity (finite number).",
        examples=[0.1784],
    )
    mean_concave_points: float = Field(
        ...,
        alias="mean concave points",
        allow_inf_nan=False,
        strict=True,
        description="mean concave points (finite number).",
        examples=[0.1144],
    )
    mean_symmetry: float = Field(
        ...,
        alias="mean symmetry",
        allow_inf_nan=False,
        strict=True,
        description="mean symmetry (finite number).",
        examples=[0.1893],
    )
    mean_fractal_dimension: float = Field(
        ...,
        alias="mean fractal dimension",
        allow_inf_nan=False,
        strict=True,
        description="mean fractal dimension (finite number).",
        examples=[0.06232],
    )
    radius_error: float = Field(
        ...,
        alias="radius error",
        allow_inf_nan=False,
        strict=True,
        description="radius error (finite number).",
        examples=[0.8426],
    )
    texture_error: float = Field(
        ...,
        alias="texture error",
        allow_inf_nan=False,
        strict=True,
        description="texture error (finite number).",
        examples=[1.199],
    )
    perimeter_error: float = Field(
        ...,
        alias="perimeter error",
        allow_inf_nan=False,
        strict=True,
        description="perimeter error (finite number).",
        examples=[7.158],
    )
    area_error: float = Field(
        ...,
        alias="area error",
        allow_inf_nan=False,
        strict=True,
        description="area error (finite number).",
        examples=[106.4],
    )
    smoothness_error: float = Field(
        ...,
        alias="smoothness error",
        allow_inf_nan=False,
        strict=True,
        description="smoothness error (finite number).",
        examples=[0.006356],
    )
    compactness_error: float = Field(
        ...,
        alias="compactness error",
        allow_inf_nan=False,
        strict=True,
        description="compactness error (finite number).",
        examples=[0.04765],
    )
    concavity_error: float = Field(
        ...,
        alias="concavity error",
        allow_inf_nan=False,
        strict=True,
        description="concavity error (finite number).",
        examples=[0.03863],
    )
    concave_points_error: float = Field(
        ...,
        alias="concave points error",
        allow_inf_nan=False,
        strict=True,
        description="concave points error (finite number).",
        examples=[0.01519],
    )
    symmetry_error: float = Field(
        ...,
        alias="symmetry error",
        allow_inf_nan=False,
        strict=True,
        description="symmetry error (finite number).",
        examples=[0.01936],
    )
    fractal_dimension_error: float = Field(
        ...,
        alias="fractal dimension error",
        allow_inf_nan=False,
        strict=True,
        description="fractal dimension error (finite number).",
        examples=[0.005252],
    )
    worst_radius: float = Field(
        ...,
        alias="worst radius",
        allow_inf_nan=False,
        strict=True,
        description="worst radius (finite number).",
        examples=[25.05],
    )
    worst_texture: float = Field(
        ...,
        alias="worst texture",
        allow_inf_nan=False,
        strict=True,
        description="worst texture (finite number).",
        examples=[36.27],
    )
    worst_perimeter: float = Field(
        ...,
        alias="worst perimeter",
        allow_inf_nan=False,
        strict=True,
        description="worst perimeter (finite number).",
        examples=[178.6],
    )
    worst_area: float = Field(
        ...,
        alias="worst area",
        allow_inf_nan=False,
        strict=True,
        description="worst area (finite number).",
        examples=[1926.0],
    )
    worst_smoothness: float = Field(
        ...,
        alias="worst smoothness",
        allow_inf_nan=False,
        strict=True,
        description="worst smoothness (finite number).",
        examples=[0.1281],
    )
    worst_compactness: float = Field(
        ...,
        alias="worst compactness",
        allow_inf_nan=False,
        strict=True,
        description="worst compactness (finite number).",
        examples=[0.5329],
    )
    worst_concavity: float = Field(
        ...,
        alias="worst concavity",
        allow_inf_nan=False,
        strict=True,
        description="worst concavity (finite number).",
        examples=[0.4251],
    )
    worst_concave_points: float = Field(
        ...,
        alias="worst concave points",
        allow_inf_nan=False,
        strict=True,
        description="worst concave points (finite number).",
        examples=[0.1941],
    )
    worst_symmetry: float = Field(
        ...,
        alias="worst symmetry",
        allow_inf_nan=False,
        strict=True,
        description="worst symmetry (finite number).",
        examples=[0.2818],
    )
    worst_fractal_dimension: float = Field(
        ...,
        alias="worst fractal dimension",
        allow_inf_nan=False,
        strict=True,
        description="worst fractal dimension (finite number).",
        examples=[0.1005],
    )


class PredictionResponse(BaseModel):
    """Result of ``POST /predict``."""

    predicted_class: int = Field(
        ..., description="Class index: 0 = malignant, 1 = benign.", examples=[0]
    )
    predicted_label: str = Field(
        ..., description="Readable class label.", examples=["malignant"]
    )
    probabilities: dict[str, float] = Field(
        ...,
        description=(
            "Probability per class label. Available because the saved "
            "LogisticRegression pipeline supports predict_proba."
        ),
        examples=[{"malignant": 1.0, "benign": 0.0}],
    )


class HealthResponse(BaseModel):
    """Result of ``GET /health``."""

    status: Literal["ok", "unhealthy"] = Field(..., examples=["ok"])
    model_loaded: bool = Field(..., examples=[True])
    detail: str | None = Field(
        default=None,
        description="Short, safe explanation when the service is unhealthy.",
    )


class ErrorResponse(BaseModel):
    """Generic error body used for 500 and 503 responses."""

    detail: str = Field(..., examples=["Model is not available."])
