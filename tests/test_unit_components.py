"""
Unit tests — individual components in isolation.

Covers DataIngestion (schema validation, target construction) and
FeatureEngineer (fit/transform, column alignment, error on unfitted use).
"""

from __future__ import annotations

import pandas as pd
import pytest

from reactivation_ml.core.data_ingestion import DataIngestion
from reactivation_ml.core.exceptions import DataIngestionError, FeatureEngineeringError
from reactivation_ml.core.feature_engineering import FeatureEngineer


def _tiny_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Attrition_Flag": ["Existing Customer", "Attrited Customer"],
            "Months_Inactive_12_mon": [3, 1],
            "Customer_Age": [45, 50],
            "Credit_Limit": [1000.0, 2000.0],
            "Total_Trans_Amt": [500, 600],
            "Total_Trans_Ct": [20, 25],
            "Gender": ["M", "F"],
        }
    )


# ---------- DataIngestion ----------
def test_schema_validation_raises_on_missing_columns():
    ingestion = DataIngestion()
    bad = _tiny_df().drop(columns=["Credit_Limit"])
    with pytest.raises(DataIngestionError):
        ingestion._validate_schema(bad)


def test_build_target_marks_existing_as_reactivable():
    ingestion = DataIngestion()
    df = _tiny_df()
    df["Months_Inactive_12_mon"] = [3, 3]  # both dormant
    dormant = ingestion.build_dormant_with_target(df)
    assert set(dormant["reactivate"]) == {0, 1}
    assert dormant.loc[dormant["Attrition_Flag"] == "Existing Customer", "reactivate"].iloc[0] == 1


# ---------- FeatureEngineer ----------
def test_feature_engineer_transform_requires_fit():
    fe = FeatureEngineer()
    with pytest.raises(FeatureEngineeringError):
        fe.transform(_tiny_df())


def test_feature_engineer_aligns_columns():
    fe = FeatureEngineer()
    cats = {c: ["A", "B"] for c in fe.cfg.categorical_cols}
    cats["Customer_Age"] = [40, 50]
    train = pd.DataFrame(cats)
    fe.fit_transform(train)
    # new data with a single row still aligns to the fitted schema
    new_row = {c: ["A"] for c in fe.cfg.categorical_cols}
    new_row["Customer_Age"] = [33]
    out = fe.transform(pd.DataFrame(new_row))
    assert list(out.columns) == fe.train_columns
    assert len(out) == 1
