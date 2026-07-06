"""
Model Service  (:8001)  —  ML microservice, single responsibility: inference.

Loads model.pkl and exposes POST /predict, which runs the internal
Pipe-and-Filter pipeline. Knows nothing about routing or logging.

Run:  uvicorn model_service.main:app --port 8001
"""
import joblib
from fastapi import FastAPI

from model_service import pipeline
from model_service.schemas import CustomerFeatures, ReactivationResponse

app = FastAPI(title="Model Service", version="1.0.0")

_bundle = joblib.load("model.pkl")
MODEL = _bundle["model"]
TRAIN_COLUMNS = _bundle["train_columns"]
CATEGORICAL_COLS = _bundle["categorical_cols"]
TRAINED_AT = _bundle.get("trained_at", "unknown")


@app.get("/health")
def health():
    return {"status": "ok", "service": "model", "trained_at": TRAINED_AT}


@app.post("/predict", response_model=ReactivationResponse)
def predict(customer: CustomerFeatures):
    result = pipeline.run_pipeline(customer.model_dump(), MODEL,
                                   TRAIN_COLUMNS, CATEGORICAL_COLS)
    return result
