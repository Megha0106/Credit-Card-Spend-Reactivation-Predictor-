"""
Inference — loading a trained bundle and scoring customers.

`Predictor` loads the saved model bundle and scores a single customer record
through a clear pipe-and-filter flow: validate -> extract -> run_model -> format.
"""

from __future__ import annotations

from typing import Any, Dict, List

import joblib
import pandas as pd

from reactivation_ml.core.config import Config, config
from reactivation_ml.core.exceptions import InferenceError
from reactivation_ml.core.logger import get_logger

logger = get_logger("predictor")


class Predictor:
    """Load a trained model bundle and produce reactivation predictions."""

    def __init__(self, model_path: str | None = None, cfg: Config = config) -> None:
        self.cfg = cfg
        path = model_path or cfg.model_path
        try:
            bundle = joblib.load(path)
        except FileNotFoundError as exc:
            logger.error("Model artifact not found at %s", path)
            raise InferenceError(f"Model artifact not found: {path}") from exc

        self.model = bundle["model"]
        self.train_columns: List[str] = bundle["train_columns"]
        self.categorical_cols: List[str] = bundle["categorical_cols"]
        self.trained_at: str = bundle.get("trained_at", "unknown")
        logger.info(
            "Loaded model (trained_at=%s, %d features)", self.trained_at, len(self.train_columns)
        )

    # ---- pipe-and-filter stages ----
    def _extract_features(self, record: Dict[str, Any]) -> pd.DataFrame:
        frame = pd.DataFrame([record])
        encoded = pd.get_dummies(frame, columns=self.categorical_cols, drop_first=True)
        return encoded.reindex(columns=self.train_columns, fill_value=0)

    def _segment(self, score: float) -> str:
        if score >= self.cfg.score_threshold:
            return "high"
        if score >= 0.5:
            return "medium"
        return "low"

    def predict(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Return the reactivation score and segment for one customer record."""
        try:
            features = self._extract_features(record)
            score = float(self.model.predict_proba(features)[:, 1][0])
        except Exception as exc:
            logger.error("Inference failed: %s", exc)
            raise InferenceError("Inference failed") from exc

        result = {"reactivation_score": round(score, 4), "segment": self._segment(score)}
        logger.info("Prediction: %s", result)
        return result
