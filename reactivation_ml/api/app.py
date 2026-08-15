"""
REST API — exposes the model's inference via FastAPI.

Good API design:
  * clear, versioned endpoints (/health, /predict)
  * typed request/response schemas (Pydantic)
  * explicit status codes (200 OK, 422 validation, 503 model unavailable)
  * input validation to reject malformed/adversarial inputs (security)

Run:  uvicorn reactivation_ml.api.app:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, status

from reactivation_ml.api.schemas import (
    CustomerFeatures,
    HealthResponse,
    PredictionResponse,
)
from reactivation_ml.core.exceptions import InferenceError
from reactivation_ml.core.logger import get_logger
from reactivation_ml.core.predictor import Predictor

logger = get_logger("api")

app = FastAPI(
    title="Credit Card Reactivation API",
    version="2.0.0",
    description="Predicts reactivation propensity for dormant credit-card customers.",
)

# Load the model once at startup; degrade gracefully if it is missing.
try:
    predictor: Predictor | None = Predictor()
except InferenceError:
    predictor = None
    logger.error("Model artifact missing at startup; /predict will return 503")


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    """Liveness/readiness probe reporting model metadata."""
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not loaded"
        )
    return HealthResponse(
        status="ok", model_trained_at=predictor.trained_at, n_features=len(predictor.train_columns)
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["inference"],
)
def predict(customer: CustomerFeatures) -> PredictionResponse:
    """Return the reactivation score and segment for one customer."""
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not loaded"
        )
    try:
        result = predictor.predict(customer.model_dump())
    except InferenceError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))
    return PredictionResponse(**result)
