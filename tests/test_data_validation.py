"""
Data validation tests + Data Quality metrics.

Validates the real dataset against the expected schema and exercises the
DataQualityMonitor metrics (schema check, missing-value rate, PSI drift).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reactivation_ml.core.config import config
from reactivation_ml.core.data_ingestion import DataIngestion
from reactivation_ml.core.data_quality import DataQualityMonitor


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return DataIngestion().load()


REQUIRED = [
    "Attrition_Flag",
    "Months_Inactive_12_mon",
    "Customer_Age",
    "Credit_Limit",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
]


# ---------- Data validation ----------
def test_dataset_has_required_columns(raw_df):
    monitor = DataQualityMonitor(REQUIRED)
    checks = monitor.schema_check(raw_df)
    assert all(checks.values())


def test_dataset_missing_value_rate_is_low(raw_df):
    monitor = DataQualityMonitor(REQUIRED)
    rate = monitor.missing_value_rate(raw_df)
    assert rate < 0.01  # Data Quality metric #1: < 1% missing


def test_target_column_is_binary(raw_df):
    dormant = DataIngestion().build_dormant_with_target(raw_df)
    assert set(dormant["reactivate"].unique()).issubset({0, 1})


# ---------- Data Quality metric: drift (PSI) ----------
def test_psi_zero_for_identical_distributions(raw_df):
    monitor = DataQualityMonitor(REQUIRED)
    col = raw_df["Total_Trans_Ct"]
    psi = monitor.population_stability_index(col, col)
    assert psi < 0.1  # identical data => no drift


def test_psi_detects_shifted_distribution(raw_df):
    monitor = DataQualityMonitor(REQUIRED)
    reference = raw_df["Total_Trans_Ct"]
    shifted = reference + reference.std() * 3  # large artificial shift
    psi = monitor.population_stability_index(reference, shifted)
    assert psi > 0.25  # Data Quality metric #2: drift detected
