"""
Standalone demonstration of the Pipe-and-Filter pattern.

Runs one customer record through each filter in turn and prints the
intermediate output of every stage, so the flow

    validate_input -> extract_features -> run_model -> format_response

is visible step by step (rather than hidden inside the Model Service).

Run:  python demo_pipeline.py
"""
import joblib

from model_service import pipeline

# A sample dormant customer (same shape the API accepts)
SAMPLE = {
    "Customer_Age": 45, "Gender": "M", "Dependent_count": 3,
    "Education_Level": "Graduate", "Marital_Status": "Married",
    "Income_Category": "$60K - $80K", "Card_Category": "Blue",
    "Months_on_book": 39, "Total_Relationship_Count": 5,
    "Contacts_Count_12_mon": 3, "Credit_Limit": 12691.0,
    "Total_Revolving_Bal": 777, "Avg_Open_To_Buy": 11914.0,
    "Total_Amt_Chng_Q4_Q1": 1.335, "Total_Trans_Amt": 4500,
    "Total_Trans_Ct": 90, "Total_Ct_Chng_Q4_Q1": 1.0,
    "Avg_Utilization_Ratio": 0.06,
}


def main() -> None:
    bundle = joblib.load("model.pkl")
    model = bundle["model"]
    train_columns = bundle["train_columns"]
    categorical_cols = bundle["categorical_cols"]

    print("=" * 60)
    print("PIPE-AND-FILTER: validate -> extract -> run_model -> format")
    print("=" * 60)

    # ---- Filter 1: validate_input ----
    clean = pipeline.validate_input(SAMPLE)
    print("\n[1] validate_input  -> cleaned record with",
          len(clean), "fields; sample:",
          {k: clean[k] for k in ("Customer_Age", "Total_Trans_Ct", "Avg_Utilization_Ratio")})

    # ---- Filter 2: extract_features ----
    features = pipeline.extract_features(clean, train_columns, categorical_cols)
    print("\n[2] extract_features -> feature matrix shape:", features.shape)
    print("    (encoded & aligned to", len(train_columns), "training columns)")

    # ---- Filter 3: run_model ----
    score = pipeline.run_model(features, model)
    print("\n[3] run_model       -> raw reactivation probability:", round(score, 4))

    # ---- Filter 4: format_response ----
    response = pipeline.format_response(score)
    print("\n[4] format_response -> final response:", response)

    print("\n" + "-" * 60)
    print("run_pipeline (all filters chained):",
          pipeline.run_pipeline(SAMPLE, model, train_columns, categorical_cols))


if __name__ == "__main__":
    main()
