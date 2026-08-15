"""
Feature engineering — encoding and column alignment.

`FeatureEngineer` turns raw customer rows into the numeric matrix the model
expects. It learns the training columns during `fit_transform` and reuses them
in `transform` so inference always matches the training schema.

Critical function #2 for logging/error-handling: `transform()`.
"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd

from reactivation_ml.core.config import Config, config
from reactivation_ml.core.exceptions import FeatureEngineeringError
from reactivation_ml.core.logger import get_logger

logger = get_logger("feature_engineering")


class FeatureEngineer:
    """One-hot encode categorical features and align to a fixed column schema."""

    def __init__(self, cfg: Config = config) -> None:
        self.cfg = cfg
        self.train_columns: Optional[List[str]] = None

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Encode the training features and remember the resulting columns."""
        encoded = pd.get_dummies(X, columns=self.cfg.categorical_cols, drop_first=True)
        self.train_columns = list(encoded.columns)
        logger.info("Fitted feature schema with %d columns", len(self.train_columns))
        return encoded

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Encode new data and align it to the fitted training columns."""
        if self.train_columns is None:
            logger.error("transform() called before fit_transform()")
            raise FeatureEngineeringError("FeatureEngineer is not fitted")

        try:
            encoded = pd.get_dummies(X, columns=self.cfg.categorical_cols, drop_first=True)
            aligned = encoded.reindex(columns=self.train_columns, fill_value=0)
        except Exception as exc:
            logger.error("Feature transformation failed: %s", exc)
            raise FeatureEngineeringError("Feature transformation failed") from exc

        return aligned
