"""
Pipe-and-Filter scoring pipeline used inside the Model Service.

    validate_input -> extract_features -> run_model -> format_response

Each filter is a pure function; run_pipeline chains them.
"""
from typing import Any, Dict, List
import pandas as pd

SCORE_THRESHOLD = 0.85


def validate_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    return dict(payload)


def extract_features(clean: Dict[str, Any], train_columns: List[str],
                     categorical_cols: List[str]) -> pd.DataFrame:
    df = pd.DataFrame([clean])
    encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    return encoded.reindex(columns=train_columns, fill_value=0)


def run_model(features: pd.DataFrame, model) -> float:
    return float(model.predict_proba(features)[:, 1][0])


def format_response(score: float) -> Dict[str, Any]:
    if score >= SCORE_THRESHOLD:
        segment = "high"
    elif score >= 0.5:
        segment = "medium"
    else:
        segment = "low"
    return {"reactivation_score": round(score, 4), "segment": segment}


def run_pipeline(payload: Dict[str, Any], model, train_columns, categorical_cols) -> Dict[str, Any]:
    clean = validate_input(payload)
    features = extract_features(clean, train_columns, categorical_cols)
    score = run_model(features, model)
    return format_response(score)
