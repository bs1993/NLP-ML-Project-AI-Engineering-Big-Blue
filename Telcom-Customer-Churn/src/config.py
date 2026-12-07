"""Central configuration: paths, columns and hyperparameters (no hardcoding elsewhere).

The tuned hyperparameters below come from Experiment 4 of
notebooks/VS_Telco_Churn_End_to_End.ipynb (GridSearch / RandomizedSearch / Optuna).
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEAN_DATA_PATH = DATA_DIR / "telco_churn_clean.csv"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "documentation" / "figures"
RESULTS_PATH = ROOT_DIR / "documentation" / "results.md"
KAGGLE_DATASET = "blastchar/telco-customer-churn"

# ---------------------------------------------------------------- columns
TARGET = "Churn"
ID_COLUMN = "customerID"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]

# ---------------------------------------------------------------- experiment settings
SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# ---------------------------------------------------------------- models
# Baseline: plain Logistic Regression with default settings (The Baseline Rule)
BASELINE_NAME = "logreg_baseline"

# Tuned models (all trained with class weights + engineered features)
LOGREG_PARAMS = {"C": 10, "class_weight": "balanced", "max_iter": 5000}

RANDOM_FOREST_PARAMS = {
    "n_estimators": 500,
    "max_depth": 8,
    "min_samples_leaf": 10,
    "max_features": "sqrt",
    "class_weight": "balanced",
}

XGBOOST_PARAMS = {                       # best Optuna trial (CV ROC-AUC 0.851)
    "n_estimators": 200,
    "max_depth": 3,
    "learning_rate": 0.03660319718304676,
    "subsample": 0.5356259208976454,
    "colsample_bytree": 0.7549369266985309,
    "min_child_weight": 2,
    "gamma": 1.4934995642643776,
    "reg_lambda": 3.84948633662346,
}

# Final model = best cross-validation ROC-AUC in the notebook
FINAL_MODEL_NAME = "xgboost_tuned"
