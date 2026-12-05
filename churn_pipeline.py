"""
AIMLCZG549 - API-driven Cloud Native Solutions - Assignment I
Telco Customer Churn - Data pipeline orchestrated with Prefect Cloud

Pipeline: ingest -> preprocess -> eda (+ feature importance)
Schedule: every 2 minutes (cron */2 * * * *)

Run:  python churn_pipeline.py        (keep the terminal open; it executes the schedule)
Test: python churn_pipeline.py --once (single run, no schedule)
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------------------------
# CONFIG - public raw URL of the dataset
# (or set the DATA_URL environment variable). Public IBM-hosted copy of the Kaggle dataset:
# "Telco Customer Churn" - no download or upload needed, the URL below works as is.
# ---------------------------------------------------------------------------
DATA_URL = os.getenv(
    "DATA_URL",
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/"
    "Telco-Customer-Churn.csv",
)
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)


@task(name="1-ingest", retries=2, retry_delay_seconds=5)
def ingest() -> pd.DataFrame:
    log = get_run_logger()
    log.info(f"Reading dataset from: {DATA_URL}")
    df = pd.read_csv(DATA_URL)
    log.info(f"Ingested {df.shape[0]} rows x {df.shape[1]} columns")
    log.info(f"Columns: {list(df.columns)}")
    return df


@task(name="2-preprocess")
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    log = get_run_logger()
    df = df.copy()

    # TotalCharges is read as text because 11 rows contain blank strings
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    log.info(f"Data types:\n{df.dtypes.to_string()}")
    log.info(f"Summary statistics (before scaling):\n{df.describe().round(2).to_string()}")
    log.info(f"Missing values BEFORE imputation:\n{df.isna().sum().to_string()}")

    num_cols = df.select_dtypes("number").columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    log.info(f"Missing values AFTER median imputation: {int(df.isna().sum().sum())}")

    df[num_cols] = MinMaxScaler().fit_transform(df[num_cols])
    log.info(f"Normalized (Min-Max 0-1) columns: {list(num_cols)}")

    create_table_artifact(
        key="summary-statistics",
        table=df.describe().round(3).reset_index().to_dict("records"),
        description="Summary statistics after imputation and normalization",
    )
    return df


@task(name="3-eda")
def eda(df: pd.DataFrame) -> None:
    log = get_run_logger()
    num = df.select_dtypes("number")

    # --- Correlation between numeric features -----------------------------
    corr = num.corr()
    log.info(f"Correlation matrix (numeric features):\n{corr.round(2).to_string()}")

    # --- Numeric vs categorical relationships -----------------------------
    log.info(
        "Mean MonthlyCharges by Churn:\n"
        f"{df.groupby('Churn')['MonthlyCharges'].mean().round(3).to_string()}"
    )
    churn_by_contract = df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean())
    log.info(f"Churn rate by Contract:\n{churn_by_contract.round(3).to_string()}")

    # --- Binning ----------------------------------------------------------
    df = df.copy()
    df["tenure_bin"] = pd.cut(
        df["tenure"], bins=4, labels=["new", "mid", "loyal", "veteran"]
    )
    log.info(f"Tenure bin counts:\n{df['tenure_bin'].value_counts().to_string()}")

    # --- Encoding (one-hot) -----------------------------------------------
    enc = pd.get_dummies(df.drop(columns=["customerID", "tenure_bin"]), drop_first=True)
    log.info(f"One-hot encoded shape: {enc.shape}")

    # --- Univariate analysis ----------------------------------------------
    plt.figure()
    sns.histplot(df["MonthlyCharges"], kde=True)
    plt.title("Univariate: MonthlyCharges distribution")
    plt.savefig(f"{OUT}/uni_hist_monthlycharges.png", bbox_inches="tight")
    plt.close()

    plt.figure()
    sns.countplot(x="Contract", data=df)
    plt.title("Univariate: Contract types")
    plt.savefig(f"{OUT}/uni_count_contract.png", bbox_inches="tight")
    plt.close()

    # --- Bivariate analysis -----------------------------------------------
    plt.figure()
    sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
    plt.title("Bivariate: MonthlyCharges vs Churn")
    plt.savefig(f"{OUT}/bi_box_charges_churn.png", bbox_inches="tight")
    plt.close()

    plt.figure()
    sns.countplot(x="Contract", hue="Churn", data=df)
    plt.title("Bivariate: Churn by Contract")
    plt.savefig(f"{OUT}/bi_count_contract_churn.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation heatmap")
    plt.savefig(f"{OUT}/heatmap_correlation.png", bbox_inches="tight")
    plt.close()
    log.info(f"Saved 5 charts to ./{OUT}")

    # --- Feature importance (Random Forest) -------------------------------
    y = enc.pop("Churn_Yes").astype(int)
    rf = RandomForestClassifier(n_estimators=100, random_state=0).fit(enc, y)
    imp = pd.Series(rf.feature_importances_, enc.columns).nlargest(10).round(4)
    log.info(f"Top 10 feature importances:\n{imp.to_string()}")

    create_markdown_artifact(
        key="feature-importance",
        markdown="## Top 10 Features (Random Forest)\n\n" + imp.to_frame("importance").to_markdown(),
        description="Feature importance for churn prediction",
    )


@flow(name="churn-data-pipeline", log_prints=True)
def churn_pipeline():
    df = ingest()
    df = preprocess(df)
    eda(df)
    print("Pipeline run completed successfully")


if __name__ == "__main__":
    if "--once" in sys.argv:
        churn_pipeline()
    else:
        churn_pipeline.serve(name="churn-every-2-min", cron="*/2 * * * *")
