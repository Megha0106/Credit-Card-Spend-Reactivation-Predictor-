"""
Model training — fitting, evaluation, and persistence.

`ModelTrainer` wraps the Random Forest, orchestrates the split + feature
engineering, computes model-quality metrics, and saves/loads the model bundle.

Critical function #3 for logging/error-handling: `train()`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from reactivation_ml.core.config import Config, config
from reactivation_ml.core.exceptions import ModelTrainingError
from reactivation_ml.core.feature_engineering import FeatureEngineer
from reactivation_ml.core.logger import get_logger

logger = get_logger("model_trainer")


class ModelTrainer:
    """Train, evaluate, and persist the reactivation classifier."""

    def __init__(self, cfg: Config = config) -> None:
        self.cfg = cfg
        self.model: RandomForestClassifier | None = None
        self.feature_engineer = FeatureEngineer(cfg)

    def _split(self, dormant: pd.DataFrame):
        X = dormant[self.cfg.feature_cols]
        y = dormant["reactivate"]
        return train_test_split(
            X, y, test_size=self.cfg.test_size, random_state=self.cfg.random_state, stratify=y
        )

    def train(self, dormant: pd.DataFrame) -> Dict[str, float]:
        """Fit the model and return model-quality metrics on the held-out set."""
        try:
            X_train, X_test, y_train, y_test = self._split(dormant)
            X_train_enc = self.feature_engineer.fit_transform(X_train)
            X_test_enc = self.feature_engineer.transform(X_test)

            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                random_state=self.cfg.random_state,
                class_weight="balanced",
            )
            self.model.fit(X_train_enc, y_train)
            logger.info("Model trained on %d rows", len(X_train_enc))
        except Exception as exc:
            logger.error("Model training failed: %s", exc)
            raise ModelTrainingError("Model training failed") from exc

        metrics = self.evaluate(X_test_enc, y_test)
        logger.info("Evaluation metrics: %s", metrics)
        return metrics

    def evaluate(self, X_test_enc: pd.DataFrame, y_test) -> Dict[str, float]:
        """Compute model-quality metrics (accuracy, precision, recall, F1, AUC)."""
        if self.model is None:
            raise ModelTrainingError("Model is not trained")
        y_pred = self.model.predict(X_test_enc)
        y_proba = self.model.predict_proba(X_test_enc)[:, 1]
        return {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall": round(recall_score(y_test, y_pred), 4),
            "f1": round(f1_score(y_test, y_pred), 4),
            "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        }

    def save(self, path: str | None = None) -> str:
        """Persist the model bundle (model + feature schema + timestamp)."""
        if self.model is None or self.feature_engineer.train_columns is None:
            raise ModelTrainingError("Nothing to save; train the model first")
        path = path or self.cfg.model_path
        bundle = {
            "model": self.model,
            "train_columns": self.feature_engineer.train_columns,
            "categorical_cols": self.cfg.categorical_cols,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        }
        joblib.dump(bundle, path)
        logger.info("Saved model bundle to %s", path)
        return path
