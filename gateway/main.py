"""
API Gateway  (:8000)  —  non-ML microservice, single responsibility:
routing / orchestration.

Receives client requests, calls the Model Service for a prediction, then
fires the result to the Logging Service. The client only ever talks to the
gateway (loose coupling between client and internal services).

Run:  uvicorn gateway.main:app --port 8000
"""
import os

import httpx
from fastapi import FastAPI, HTTPException

from model_service.schemas import CustomerFeatures

app = FastAPI(title="API Gateway", version="1.0.0")

MODEL_URL = os.getenv("MODEL_URL", "http://127.0.0.1:8001")
LOGGING_URL = os.getenv("LOGGING_URL", "http://127.0.0.1:8002")


@app.get("/health")
def health():
    return {"status": "ok", "service": "gateway"}


@app.post("/predict")
def predict(customer: CustomerFeatures):
    # 1) route to Model Service (inference)
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.post(f"{MODEL_URL}/predict", json=customer.model_dump())
            r.raise_for_status()
            result = r.json()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Model Service error: {exc}")

    # 2) fire-and-forget to Logging Service (observability)
    try:
        with httpx.Client(timeout=10.0) as client:
            client.post(f"{LOGGING_URL}/log", json={
                "customer_id": customer.Customer_Age,   # demo id; real system uses CLIENTNUM
                "reactivation_score": result["reactivation_score"],
                "segment": result["segment"],
            })
    except httpx.HTTPError:
        pass  # logging failure must not break the prediction response

    return result
