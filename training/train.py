"""
Offline training — produces model.pkl consumed by the Model Service.

Reads BankChurners.csv, builds the dormant population and a leakage-free target
from Attrition_Flag, trains a Random Forest, and saves a bundle
(model + training columns + timestamp).

Run:  python training/train.py
"""
from datetime import datetime

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

DATA_PATH = "data/BankChurners.csv"
MODEL_PATH = "model.pkl"
DORMANCY_MONTHS = 2

CATEGORICAL_COLS = ["Gender", "Education_Level", "Marital_Status",
                    "Income_Category", "Card_Category"]
FEATURE_COLS = [
    "Customer_Age", "Gender", "Dependent_count", "Education_Level",
    "Marital_Status", "Income_Category", "Card_Category",
    "Months_on_book", "Total_Relationship_Count", "Contacts_Count_12_mon",
    "Credit_Limit", "Total_Revolving_Bal", "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt", "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio",
]


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df = df.loc[:, ~df.columns.str.contains("Naive_Bayes")]
    df["is_dormant"] = (df["Months_Inactive_12_mon"] >= DORMANCY_MONTHS).astype(int)
    dormant = df[df["is_dormant"] == 1].copy()
    dormant["reactivate"] = (dormant["Attrition_Flag"] == "Existing Customer").astype(int)

    X = dormant[FEATURE_COLS]
    y = dormant["reactivate"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    X_train_enc = pd.get_dummies(X_train, columns=CATEGORICAL_COLS, drop_first=True)
    X_test_enc = pd.get_dummies(X_test, columns=CATEGORICAL_COLS, drop_first=True)
    X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)

    model = RandomForestClassifier(n_estimators=200, max_depth=8,
                                   random_state=42, class_weight="balanced")
    model.fit(X_train_enc, y_train)

    proba = model.predict_proba(X_test_enc)[:, 1]
    print(classification_report(y_test, model.predict(X_test_enc)))
    print("AUC-ROC:", round(roc_auc_score(y_test, proba), 4))

    joblib.dump({
        "model": model,
        "train_columns": list(X_train_enc.columns),
        "categorical_cols": CATEGORICAL_COLS,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }, MODEL_PATH)
    print(f"Saved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
