"""
Data ingestion — loading, validation, and target construction.

Encapsulates all raw-data concerns behind a `DataIngestion` class:
  * loads the CSV and drops the leakage-prone pre-computed columns
  * validates the schema (required columns, non-empty)
  * builds the dormant population and the leakage-free target

Critical function #1 for logging/error-handling: `load()`.
"""

from __future__ import annotations

from typing import List

import pandas as pd

from reactivation_ml.core.config import Config, config
from reactivation_ml.core.exceptions import DataIngestionError
from reactivation_ml.core.logger import get_logger

logger = get_logger("data_ingestion")


class DataIngestion:
    """Load and validate the credit-card dataset, and derive the target."""

    REQUIRED_COLUMNS: List[str] = [
        "Attrition_Flag",
        "Months_Inactive_12_mon",
        "Customer_Age",
        "Credit_Limit",
        "Total_Trans_Amt",
        "Total_Trans_Ct",
    ]

    def __init__(self, cfg: Config = config) -> None:
        self.cfg = cfg

    def load(self) -> pd.DataFrame:
        """Load the raw CSV, drop leakage columns, and validate the schema."""
        try:
            df = pd.read_csv(self.cfg.data_path)
        except FileNotFoundError as exc:
            logger.error("Dataset not found at %s", self.cfg.data_path)
            raise DataIngestionError(f"Dataset not found: {self.cfg.data_path}") from exc
        except Exception as exc:  # pragma: no cover - unexpected parse error
            logger.error("Failed to read dataset: %s", exc)
            raise DataIngestionError("Failed to read dataset") from exc

        df = df.loc[:, ~df.columns.str.contains("Naive_Bayes")]
        logger.info("Loaded dataset with shape %s", df.shape)

        self._validate_schema(df)
        return df

    def _validate_schema(self, df: pd.DataFrame) -> None:
        """Ensure required columns exist and the frame is non-empty."""
        if df.empty:
            logger.error("Loaded dataset is empty")
            raise DataIngestionError("Loaded dataset is empty")

        missing = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            logger.error("Missing required columns: %s", missing)
            raise DataIngestionError(f"Missing required columns: {missing}")

        n_missing = int(df.isnull().sum().sum())
        if n_missing:
            logger.warning("Dataset contains %d missing values", n_missing)
        else:
            logger.info("Schema validation passed; no missing values")

    def build_dormant_with_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter to dormant customers and add the leakage-free `reactivate` target."""
        df = df.copy()
        df["is_dormant"] = (df["Months_Inactive_12_mon"] >= self.cfg.dormancy_months).astype(int)
        dormant = df[df["is_dormant"] == 1].copy()
        if dormant.empty:
            logger.error("No dormant customers found for threshold %d", self.cfg.dormancy_months)
            raise DataIngestionError("No dormant customers found")

        dormant["reactivate"] = (
            dormant["Attrition_Flag"] == self.cfg.target_positive_label
        ).astype(int)
        logger.info(
            "Dormant population: %d rows | reactivable share: %.1f%%",
            len(dormant),
            100 * dormant["reactivate"].mean(),
        )
        return dormant
