"""
Integration tests — the REST API end to end via FastAPI TestClient.

Exercises the full stack (schema validation -> Predictor -> response) and the
documented status codes (200 success, 422 validation error).
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from reactivation_ml.api.app import app

client = TestClient(app)

VALID = {
    "Customer_Age": 45,
    "Gender": "M",
    "Dependent_count": 3,
    "Education_Level": "Graduate",
    "Marital_Status": "Married",
    "Income_Category": "$60K - $80K",
    "Card_Category": "Blue",
    "Months_on_book": 39,
    "Total_Relationship_Count": 5,
    "Contacts_Count_12_mon": 3,
    "Credit_Limit": 12691.0,
    "Total_Revolving_Bal": 777,
    "Avg_Open_To_Buy": 11914.0,
    "Total_Amt_Chng_Q4_Q1": 1.335,
    "Total_Trans_Amt": 1144,
    "Total_Trans_Ct": 42,
    "Total_Ct_Chng_Q4_Q1": 1.625,
    "Avg_Utilization_Ratio": 0.061,
}


def test_health_endpoint_returns_200():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_endpoint_returns_valid_response():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["reactivation_score"] <= 1.0
    assert body["segment"] in {"high", "medium", "low"}


def test_predict_rejects_out_of_range_value():
    bad = dict(VALID)
    bad["Avg_Utilization_Ratio"] = 5.0  # must be <= 1
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_rejects_missing_field():
    incomplete = dict(VALID)
    del incomplete["Credit_Limit"]
    assert client.post("/predict", json=incomplete).status_code == 422
