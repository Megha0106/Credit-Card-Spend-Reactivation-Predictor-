"""
Exploratory Data Analysis (EDA) — Credit Card Spend Reactivation Predictor
==========================================================================


    eda_1_univariate.jpg   - distributions of status, age, inactivity, txn count
    eda_2_bivariate.jpg    - key features by customer status (boxplots)
    eda_3_correlation.jpg  - correlation heatmap of numeric features
    eda_4_target.jpg       - target balance within the dormant population

Run:  python eda.py
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

DATA_PATH = "BankChurners.csv"
SAVE_KWARGS = dict(dpi=130, bbox_inches="tight", format="jpg")


def load_data(path: str) -> pd.DataFrame:
    """Load the dataset and drop the two pre-computed Naive_Bayes columns."""
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.contains("Naive_Bayes")]
    return df


def dataset_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Print shape, missing values, class balance, dormant population, and stats."""
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print("Shape:", df.shape)
    print("Missing values:", df.isnull().sum().sum())
    print("\nCustomer status distribution:")
    print(df["Attrition_Flag"].value_counts())

    df["is_dormant"] = (df["Months_Inactive_12_mon"] >= 2).astype(int)
    dormant = df[df["is_dormant"] == 1].copy()
    dormant["reactivate"] = (dormant["Attrition_Flag"] == "Existing Customer").astype(int)

    print("\nDormant customers (Months_Inactive >= 2):", len(dormant))
    print("Reactivable share: {:.1%}".format(dormant["reactivate"].mean()))

    print("\nSummary statistics (key numeric features):")
    keys = ["Customer_Age", "Credit_Limit", "Total_Trans_Amt", "Total_Trans_Ct",
            "Total_Revolving_Bal", "Avg_Utilization_Ratio", "Months_Inactive_12_mon"]
    print(df[keys].describe().round(2).to_string())
    return dormant


def plot_univariate(df: pd.DataFrame) -> None:
    """Figure 1 - univariate distributions."""
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))

    df["Attrition_Flag"].value_counts().plot(
        kind="bar", ax=ax[0, 0], color=["#4c72b0", "#dd8452"])
    ax[0, 0].set_title("Customer Status (target source)")
    ax[0, 0].tick_params(axis="x", rotation=10)
    ax[0, 0].set_ylabel("Count")

    sns.histplot(df["Customer_Age"], bins=25, ax=ax[0, 1], color="#4c72b0")
    ax[0, 1].set_title("Customer Age distribution")

    sns.countplot(x="Months_Inactive_12_mon", data=df, ax=ax[1, 0], color="#55a868")
    ax[1, 0].set_title("Months Inactive (12 months)")

    sns.histplot(df["Total_Trans_Ct"], bins=25, ax=ax[1, 1], color="#c44e52")
    ax[1, 1].set_title("Total Transaction Count distribution")

    plt.tight_layout()
    plt.savefig("eda_1_univariate.jpg", **SAVE_KWARGS)
    plt.close()


def plot_bivariate(df: pd.DataFrame) -> None:
    """Figure 2 - key features by customer status."""
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))

    sns.boxplot(x="Attrition_Flag", y="Total_Trans_Ct", data=df, ax=ax[0, 0])
    ax[0, 0].set_title("Transaction Count by Status")
    ax[0, 0].tick_params(axis="x", rotation=10)

    sns.boxplot(x="Attrition_Flag", y="Total_Trans_Amt", data=df, ax=ax[0, 1])
    ax[0, 1].set_title("Transaction Amount by Status")
    ax[0, 1].tick_params(axis="x", rotation=10)

    sns.boxplot(x="Attrition_Flag", y="Total_Ct_Chng_Q4_Q1", data=df, ax=ax[1, 0])
    ax[1, 0].set_title("Q4/Q1 Count Change by Status")
    ax[1, 0].tick_params(axis="x", rotation=10)

    sns.boxplot(x="Attrition_Flag", y="Avg_Utilization_Ratio", data=df, ax=ax[1, 1])
    ax[1, 1].set_title("Avg Utilization Ratio by Status")
    ax[1, 1].tick_params(axis="x", rotation=10)

    plt.tight_layout()
    plt.savefig("eda_2_bivariate.jpg", **SAVE_KWARGS)
    plt.close()


def plot_correlation(df: pd.DataFrame) -> None:
    """Figure 3 - correlation heatmap of numeric features."""
    num = ["Customer_Age", "Credit_Limit", "Total_Revolving_Bal", "Avg_Open_To_Buy",
           "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt", "Total_Trans_Ct",
           "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio", "Months_Inactive_12_mon",
           "Total_Relationship_Count"]

    plt.figure(figsize=(11, 8))
    sns.heatmap(df[num].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0,
                annot_kws={"size": 8}, cbar_kws={"shrink": 0.8})
    plt.title("Correlation Heatmap (numeric features)")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig("eda_3_correlation.jpg", **SAVE_KWARGS)
    plt.close()


def plot_target_balance(dormant: pd.DataFrame) -> None:
    """Figure 4 - target balance within dormant customers."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

    (dormant["reactivate"].map({1: "Reactivable\n(Existing)", 0: "Lost\n(Attrited)"})
     .value_counts().plot(kind="bar", ax=ax[0], color=["#55a868", "#c44e52"]))
    ax[0].set_title("Target balance within dormant customers")
    ax[0].tick_params(axis="x", rotation=0)
    ax[0].set_ylabel("Count")

    sns.boxplot(x=dormant["reactivate"].map({1: "Reactivable", 0: "Lost"}),
                y=dormant["Total_Trans_Ct"], ax=ax[1])
    ax[1].set_title("Transaction Count by target class")
    ax[1].set_xlabel("")

    plt.tight_layout()
    plt.savefig("eda_4_target.jpg", **SAVE_KWARGS)
    plt.close()


def main() -> None:
    df = load_data(DATA_PATH)
    dormant = dataset_overview(df)

    plot_univariate(df)
    plot_bivariate(df)
    plot_correlation(df)
    plot_target_balance(dormant)

    print("\nSaved charts: eda_1_univariate.jpg, eda_2_bivariate.jpg, "
          "eda_3_correlation.jpg, eda_4_target.jpg")


if __name__ == "__main__":
    main()
