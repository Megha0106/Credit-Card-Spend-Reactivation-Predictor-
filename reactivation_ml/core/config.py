"""Central configuration for the Reactivation ML package."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class Config:
    """Immutable configuration shared across the pipeline."""

    data_path: str = "data/BankChurners.csv"
    model_path: str = "artifacts/model.pkl"
    dormancy_months: int = 2
    test_size: float = 0.2
    random_state: int = 42
    score_threshold: float = 0.85

    target_positive_label: str = "Existing Customer"

    categorical_cols: List[str] = field(
        default_factory=lambda: [
            "Gender",
            "Education_Level",
            "Marital_Status",
            "Income_Category",
            "Card_Category",
        ]
    )
    feature_cols: List[str] = field(
        default_factory=lambda: [
            "Customer_Age",
            "Gender",
            "Dependent_count",
            "Education_Level",
            "Marital_Status",
            "Income_Category",
            "Card_Category",
            "Months_on_book",
            "Total_Relationship_Count",
            "Contacts_Count_12_mon",
            "Credit_Limit",
            "Total_Revolving_Bal",
            "Avg_Open_To_Buy",
            "Total_Amt_Chng_Q4_Q1",
            "Total_Trans_Amt",
            "Total_Trans_Ct",
            "Total_Ct_Chng_Q4_Q1",
            "Avg_Utilization_Ratio",
        ]
    )


config = Config()
