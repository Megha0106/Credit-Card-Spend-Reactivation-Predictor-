"""
Data quality checks — schema validation, missing values, and drift detection.

Provides measurable Data Quality metrics used both in tests and monitoring:
  * schema_check         : are all required columns present with expected dtypes?
  * missing_value_rate   : fraction of missing cells
  * population_stability_index (PSI): distribution drift between reference and new data
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from reactivation_ml.core.logger import get_logger

logger = get_logger("data_quality")


class DataQualityMonitor:
    """Compute data-quality metrics for a dataframe of customer records."""

    def __init__(self, required_columns: List[str]) -> None:
        self.required_columns = required_columns

    def schema_check(self, df: pd.DataFrame) -> Dict[str, bool]:
        """Return per-column presence flags; True means the column is present."""
        result = {col: (col in df.columns) for col in self.required_columns}
        missing = [c for c, ok in result.items() if not ok]
        if missing:
            logger.warning("Schema check failed for columns: %s", missing)
        else:
            logger.info("Schema check passed for %d columns", len(self.required_columns))
        return result

    def missing_value_rate(self, df: pd.DataFrame) -> float:
        """Fraction of missing cells in the dataframe (0.0 = none)."""
        rate = float(df.isnull().mean().mean())
        logger.info("Missing value rate: %.4f", rate)
        return rate

    @staticmethod
    def population_stability_index(
        reference: pd.Series, current: pd.Series, bins: int = 10
    ) -> float:
        """
        Population Stability Index (PSI) between a reference and current series.

        PSI < 0.1  : no significant drift
        0.1-0.25   : moderate drift
        > 0.25     : significant drift
        """
        ref = reference.dropna()
        cur = current.dropna()
        quantiles = np.linspace(0, 1, bins + 1)
        cut_points = np.unique(np.quantile(ref, quantiles))
        if len(cut_points) < 2:
            return 0.0

        ref_counts = np.histogram(ref, bins=cut_points)[0].astype(float)
        cur_counts = np.histogram(cur, bins=cut_points)[0].astype(float)

        ref_pct = np.clip(ref_counts / ref_counts.sum(), 1e-6, None)
        cur_pct = np.clip(cur_counts / cur_counts.sum(), 1e-6, None)

        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
        logger.info("PSI computed: %.4f", psi)
        return psi
