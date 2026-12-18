"""FastAPI application serving the saved breast-cancer pipeline.

Flow: HTTP/JSON request -> FastAPI endpoint -> Pydantic validation ->
saved fitted pipeline (loaded once at startup, reused) -> structured JSON.

Run (from the project root):
    uv run uvicorn production_app.api:app --host 127.0.0.1 --port 8000
Interactive docs: http://127.0.0.1:8000/docs

The model is never trained or refitted here; the endpoints only call
``model_service.load_artifact`` (once) and ``model_service.predict``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from production_app import __version__
from production_app.config import get_settings
from production_app.logging_config import configure_logging, get_logger
from production_app.model_service import (
    InvalidInputError,
    ModelArtifact,
    ModelNotFoundError,
    load_artifact,
    predict,
)
from production_app.schemas import (
    ErrorResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

logger = get_logger(__name__)

MODEL_UNAVAILABLE = "Model is not available. Train the model and restart the service."


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the saved pipeline once at startup; never crash if it is unavailable."""
    settings = get_settings()
    configure_logging(settings.log_level)
    app.state.artifact = None
    try:
        app.state.artifact = load_artifact(settings.model_path)
        logger.info("API started with model loaded (env=%s)", settings.app_env)
    except ModelNotFoundError as exc:
        logger.warning("API started WITHOUT a model: %s", exc)
    except Exception:
        # Corrupt/incompatible artifact: keep the service up (unhealthy) but
        # record the full traceback server-side.
        logger.exception("API started WITHOUT a model: artifact failed to load")
    yield
    logger.info("API shutting down")


app = FastAPI(
    title="Breast Cancer Prediction API",
    version=__version__,
    description=(
        "Serves the saved scikit-learn pipeline (StandardScaler + Logistic "
        "Regression) trained in Assignment 01. Inputs are validated with Pydantic; "
        "the model is loaded once and never retrained."
    ),
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return clear 422 errors (field, message, type) without echoing input values.

    Echoing the raw input is unnecessary and breaks on values such as NaN.
    """
    errors = [
        {
            "loc": [str(part) for part in err["loc"]],
            "msg": err["msg"],
            "type": err["type"],
        }
        for err in exc.errors()
    ]
    logger.info("Rejected request with %d validation error(s)", len(errors))
    return JSONResponse(status_code=422, content={"detail": errors})


def get_artifact(request: Request) -> ModelArtifact:
    """Dependency: the loaded artifact, or a controlled 503 if there is none."""
    artifact: ModelArtifact | None = request.app.state.artifact
    if artifact is None:
        raise HTTPException(status_code=503, detail=MODEL_UNAVAILABLE)
    return artifact


@app.get(
    "/health",
    response_model=HealthResponse,
    response_model_exclude_none=True,
    responses={503: {"model": HealthResponse, "description": "Model not loaded."}},
    summary="Service and model status",
)
def health(request: Request, response: Response) -> HealthResponse:
    """Report 200/ok when the model is loaded, otherwise 503/unhealthy."""
    if request.app.state.artifact is None:
        response.status_code = 503
        return HealthResponse(
            status="unhealthy", model_loaded=False, detail=MODEL_UNAVAILABLE
        )
    return HealthResponse(status="ok", model_loaded=True)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        422: {"description": "Request body failed validation."},
        500: {"model": ErrorResponse, "description": "Unexpected server error."},
        503: {"model": ErrorResponse, "description": "Model not available."},
    },
    summary="Predict the class of one observation",
)
def predict_endpoint(
    payload: PredictionRequest,
    artifact: Annotated[ModelArtifact, Depends(get_artifact)],
) -> PredictionResponse:
    """Validate (Pydantic), predict with the saved pipeline, shape the response."""
    try:
        result = predict(artifact, [payload.model_dump(by_alias=True)])[0]
    except InvalidInputError as exc:
        # Pydantic should already have caught this; keep the client message generic.
        logger.warning("Input rejected by model service: %s", exc)
        raise HTTPException(status_code=422, detail="Invalid input.") from exc
    except Exception as exc:
        logger.exception("Unexpected error during prediction")
        raise HTTPException(status_code=500, detail="Internal server error.") from exc

    logger.info("Served prediction: %s", result.class_name)
    return PredictionResponse(
        predicted_class=result.label,
        predicted_label=result.class_name,
        probabilities=result.probabilities,
    )
