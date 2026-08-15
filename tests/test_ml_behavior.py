"""
ML-specific tests.

Training tests:
  * the model can (over)fit a small batch -> learning capacity check
  * model-quality metrics clear sane thresholds on a held-out split

Inference tests:
  * output shape/range checks (score in [0, 1], valid segment)
  * directional test: a more-engaged customer scores >= a less-engaged one
"""

from __future__ import annotations

import pandas as pd
import pytest

from reactivation_ml.core.data_ingestion import DataIngestion
from reactivation_ml.core.model_trainer import ModelTrainer
from reactivation_ml.core.predictor import Predictor


@pytest.fixture(scope="module")
def dormant() -> pd.DataFrame:
    ingestion = DataIngestion()
    return ingestion.build_dormant_with_target(ingestion.load())


@pytest.fixture(scope="module")
def trained_metrics(dormant):
    trainer = ModelTrainer()
    metrics = trainer.train(dormant)
    trainer.save()  # refresh model.pkl for the inference tests
    return metrics


# ---------- Training tests ----------
def test_model_can_overfit_small_batch(dormant):
    """A high-capacity model should fit a tiny batch almost perfectly."""
    small = dormant.sample(n=60, random_state=0)
    trainer = ModelTrainer()
    X = trainer.feature_engineer.fit_transform(small[trainer.cfg.feature_cols])
    from sklearn.ensemble import RandomForestClassifier

    clf = RandomForestClassifier(n_estimators=50, random_state=0)
    clf.fit(X, small["reactivate"])
    train_acc = clf.score(X, small["reactivate"])
    assert train_acc > 0.95  # learns the small batch


def test_model_quality_metrics_meet_thresholds(trained_metrics):
    """Model Quality metrics #1 and #2: F1 and ROC-AUC clear sane bars."""
    assert trained_metrics["f1"] >= 0.60
    assert trained_metrics["roc_auc"] >= 0.70


# ---------- Inference tests ----------
HIGH = {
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
    "Total_Trans_Amt": 4500,
    "Total_Trans_Ct": 90,
    "Total_Ct_Chng_Q4_Q1": 1.0,
    "Avg_Utilization_Ratio": 0.06,
}


def test_inference_output_shape_and_range(trained_metrics):
    predictor = Predictor()
    result = predictor.predict(HIGH)
    assert set(result.keys()) == {"reactivation_score", "segment"}
    assert 0.0 <= result["reactivation_score"] <= 1.0
    assert result["segment"] in {"high", "medium", "low"}


def test_inference_directional_engagement(trained_metrics):
    """A highly engaged customer should not score below a disengaged one."""
    predictor = Predictor()
    low = dict(HIGH)
    low.update(
        {
            "Total_Trans_Amt": 600,
            "Total_Trans_Ct": 15,
            "Total_Ct_Chng_Q4_Q1": 0.3,
            "Total_Relationship_Count": 1,
        }
    )
    assert (
        predictor.predict(HIGH)["reactivation_score"]
        >= predictor.predict(low)["reactivation_score"]
    )
