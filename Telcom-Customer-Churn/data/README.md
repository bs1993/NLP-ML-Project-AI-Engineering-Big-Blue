# Data

The dataset is **not** stored in git. Each team member gets it locally.

## Option A: automatic
`python -m src.preprocess` (or the notebook) downloads it from Kaggle with `kagglehub` if `WA_Fn-UseC_-Telco-Customer-Churn.csv` is missing from this folder.

## Option B: manual
1. Go to https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. Click **Download** and unzip.
3. Put `WA_Fn-UseC_-Telco-Customer-Churn.csv` in this `data/` folder.

## Files
| File | Created by | Description |
|---|---|---|
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Kaggle | Raw data: 7,043 customers × 21 columns |
| `telco_churn_clean.csv` | `src/preprocess.py` / notebook | Cleaned data: 7,032 customers (11 blank `TotalCharges` rows dropped) |

## Columns
| Column | Description |
|---|---|
| `customerID` | Unique ID (dropped before training) |
| `gender`, `SeniorCitizen`, `Partner`, `Dependents` | Demographics |
| `tenure` | Months with the company |
| `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | Subscribed services |
| `Contract`, `PaperlessBilling`, `PaymentMethod` | Account information |
| `MonthlyCharges`, `TotalCharges` | Billing (`TotalCharges` is text with 11 blanks in the raw file) |
| **`Churn`** | **Target**: left within the last month (Yes / No) |
