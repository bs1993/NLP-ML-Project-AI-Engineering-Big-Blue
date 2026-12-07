"""Data loading, cleaning, feature engineering and preprocessing.

Same steps as sections 2-8 of notebooks/VS_Telco_Churn_End_to_End.ipynb.

Usage (from the project root):
    python -m src.preprocess        # cleans the raw CSV and saves data/telco_churn_clean.csv
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config


# ---------------------------------------------------------------- 1. load
def load_raw_data(path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV; download it from Kaggle first if it is missing."""
    path = Path(path)
    if not path.exists():
        import kagglehub

        cache_dir = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(cache_dir / path.name, path)
        print(f"Downloaded dataset to {path}")
    return pd.read_csv(path)


# ---------------------------------------------------------------- 2. clean
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the data quality issues found in the notebook.

    - strip whitespace in text columns
    - TotalCharges: text -> numeric; drop the 11 rows with blanks
      (brand-new customers with tenure 0, none of them churned)
    - SeniorCitizen 0/1 -> No/Yes (same format as the other Yes/No columns)
    """
    df = df.copy()
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    df[text_cols] = df[text_cols].apply(lambda s: s.str.strip())

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace("", np.nan), errors="coerce")
    df = df.loc[df["TotalCharges"].notna()].reset_index(drop=True)

    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


# ---------------------------------------------------------------- 3. X / y and split
def get_features_target(df: pd.DataFrame):
    """X = customer features (no ID, no target); y = 1 churn / 0 stay."""
    X = df.drop(columns=[config.TARGET, config.ID_COLUMN])
    y = (df[config.TARGET] == "Yes").astype(int)
    return X, y


def load_train_test():
    """Load -> clean -> stratified 80/20 split. Same split as the notebook (fixed seed)."""
    X, y = get_features_target(clean_data(load_raw_data()))
    return train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                            random_state=config.SEED)


# ---------------------------------------------------------------- 4. feature engineering
def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Engineered features from the EDA + merge of redundant categories."""
    X = X.copy()
    X["num_addons"] = (X[config.ADDONS] == "Yes").sum(axis=1)
    X["is_new_customer"] = (X["tenure"] <= 12).astype(int)
    X["is_month_to_month"] = (X["Contract"] == "Month-to-month").astype(int)
    X["avg_monthly_spend"] = np.where(X["tenure"] > 0,
                                      X["TotalCharges"] / X["tenure"].clip(lower=1),
                                      X["MonthlyCharges"])
    X["charges_vs_avg"] = X["MonthlyCharges"] - X["avg_monthly_spend"]

    # "No internet service" / "No phone service" -> "No"
    # (that information is already in InternetService and PhoneService)
    X[config.ADDONS] = X[config.ADDONS].replace("No internet service", "No")
    X["MultipleLines"] = X["MultipleLines"].replace("No phone service", "No")
    return X


def feature_engineering_step() -> FunctionTransformer:
    """Wrap add_features so it runs inside the model pipeline."""
    return FunctionTransformer(add_features)


# ---------------------------------------------------------------- 5. encoding & scaling
def build_preprocessor() -> ColumnTransformer:
    """StandardScaler for numeric columns, OneHotEncoder for text columns (selected by dtype)."""
    return ColumnTransformer(
        [("num", StandardScaler(), make_column_selector(dtype_include="number")),
         ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
          make_column_selector(dtype_exclude="number"))],
        verbose_feature_names_out=False,
    )


def main():
    raw = load_raw_data()
    clean = clean_data(raw)
    config.CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(config.CLEAN_DATA_PATH, index=False)
    print(f"Raw: {raw.shape} -> clean: {clean.shape} (dropped {len(raw) - len(clean)} rows)")
    print(f"Churn rate: {(clean[config.TARGET] == 'Yes').mean():.1%}")
    print(f"Saved {config.CLEAN_DATA_PATH.relative_to(config.ROOT_DIR)}")

    X, _ = get_features_target(clean)
    prep = build_preprocessor().fit(add_features(X))
    print(f"{X.shape[1]} original columns -> {len(prep.get_feature_names_out())} model inputs")


if __name__ == "__main__":
    main()
