# Telco Customer Churn – Prefect Cloud Data Pipeline

API-driven Cloud Native Solutions, Assignment I

A cloud-orchestrated data pipeline for a telecom churn use case, scheduled on **Prefect Cloud** to run every 2 minutes, with the application details tested through Prefect's REST API in **Postman**.

## Business problem
Predict which telecom customers are likely to churn and find the factors most associated with churn, so retention offers can be targeted.

## Dataset
Telco Customer Churn (7,043 rows, 21 columns), read from the public URL:
`https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`

## Pipeline
`ingest -> preprocess -> eda + feature importance`

| Task | What it does |
|---|---|
| 1-ingest | Reads the CSV, logs shape and columns (2 retries) |
| 2-preprocess | Fixes TotalCharges type, logs dtypes, summary stats and missing values, median imputation, Min-Max normalisation, summary-statistics artifact |
| 3-eda | Correlation, group statistics, binning, one-hot encoding, 2 univariate + 3 bivariate charts, Random Forest feature importance artifact |

Schedule: cron `*/2 * * * *` (deployment `churn-every-2-min`). Logs and artifacts appear on the Prefect Cloud dashboard.

## Run it
```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
prefect cloud login
python churn_pipeline.py       # keep running; use --once for a single test run
```

## API testing
Import `Prefect_API_Tests.postman_collection.json` into Postman and set two variables:

- `base` = `https://api.prefect.cloud/api/accounts/<ACCOUNT_ID>/workspaces/<WORKSPACE_ID>`
- `key` = your Prefect API key (never commit it)

Requests: flows, deployments, flow runs, logs, artifacts, work pools, plus 401, 404 and 422 error cases.

## Group members
| Name | ID | Contribution |
|---|---|---|
| GOUTHAM G M | 2025AA05592 | 
| GURLEEN KAUR | 2025AB05192 | 
| MANONEETA MARY MASIH | 2025AA05956 | 
| P VENKATA THANMAYEE | 2025AA05565 | 

