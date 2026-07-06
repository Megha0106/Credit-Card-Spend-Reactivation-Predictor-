"""
Quality-attribute tests for the microservices demo.

Because live cross-service HTTP needs the servers running, these tests exercise
each service directly with FastAPI's TestClient and verify the gateway's
orchestration by monkeypatching its HTTP calls to the in-process services.

Run:  pytest tests/ -v
"""
import httpx
from fastapi.testclient import TestClient

from model_service.main import app as model_app
from logging_service.main import app as logging_app
import gateway.main as gw

model_client = TestClient(model_app)
logging_client = TestClient(logging_app)

VALID = {
    "Customer_Age": 45, "Gender": "M", "Dependent_count": 3,
    "Education_Level": "Graduate", "Marital_Status": "Married",
    "Income_Category": "$60K - $80K", "Card_Category": "Blue",
    "Months_on_book": 39, "Total_Relationship_Count": 5,
    "Contacts_Count_12_mon": 3, "Credit_Limit": 12691.0,
    "Total_Revolving_Bal": 777, "Avg_Open_To_Buy": 11914.0,
    "Total_Amt_Chng_Q4_Q1": 1.335, "Total_Trans_Amt": 1144,
    "Total_Trans_Ct": 42, "Total_Ct_Chng_Q4_Q1": 1.625,
    "Avg_Utilization_Ratio": 0.061,
}


def test_model_service_health():
    assert model_client.get("/health").json()["service"] == "model"


def test_model_service_predicts_probability():
    r = model_client.post("/predict", json=VALID)
    assert r.status_code == 200
    assert 0.0 <= r.json()["reactivation_score"] <= 1.0


def test_model_service_rejects_bad_input():
    bad = dict(VALID); bad["Avg_Utilization_Ratio"] = 5.0
    assert model_client.post("/predict", json=bad).status_code == 422


def test_logging_service_stores_records():
    logging_client.post("/log", json={"customer_id": 1,
                                       "reactivation_score": 0.9, "segment": "high"})
    hist = logging_client.get("/history").json()
    assert hist["count"] >= 1


def test_gateway_orchestrates_both_services(monkeypatch):
    """Gateway should call model then logging; route both to in-process clients."""
    class _Client:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, url, json=None):
            if url.endswith("/predict"):
                return model_client.post("/predict", json=json)
            return logging_client.post("/log", json=json)
    monkeypatch.setattr(gw.httpx, "Client", _Client)

    gw_client = TestClient(gw.app)
    r = gw_client.post("/predict", json=VALID)
    assert r.status_code == 200
    assert "reactivation_score" in r.json()
