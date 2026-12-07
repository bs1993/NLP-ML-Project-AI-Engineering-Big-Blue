"""Train the baseline and the three tuned models, pick the decision threshold, save to models/.

Same setup as the final section of notebooks/VS_Telco_Churn_End_to_End.ipynb:
engineered features + class weights + tuned hyperparameters (src/config.py),
and an F1-optimal threshold chosen from out-of-fold predictions on the training set.

Usage (from the project root):
    python -m src.train
"""
import joblib
import numpy as np
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from src import config
from src.preprocess import build_preprocessor, feature_engineering_step, load_train_test


def make_pipeline(model, features: bool = True) -> Pipeline:
    """[feature engineering] -> scaling + one-hot -> model."""
    steps = [("features", feature_engineering_step())] if features else []
    steps += [("preprocess", build_preprocessor()), ("model", model)]
    return Pipeline(steps)


def get_models(neg_pos_ratio: float) -> dict:
    """name -> (pipeline, tune_threshold). neg_pos_ratio = #stay / #churn in the training set."""
    return {
        config.BASELINE_NAME: (
            make_pipeline(LogisticRegression(max_iter=2000, random_state=config.SEED), features=False),
            False,
        ),
        "logreg_tuned": (
            make_pipeline(LogisticRegression(random_state=config.SEED, **config.LOGREG_PARAMS)),
            True,
        ),
        "random_forest_tuned": (
            make_pipeline(RandomForestClassifier(random_state=config.SEED, n_jobs=-1,
                                                 **config.RANDOM_FOREST_PARAMS)),
            True,
        ),
        "xgboost_tuned": (
            make_pipeline(XGBClassifier(random_state=config.SEED, eval_metric="logloss", n_jobs=-1,
                                        scale_pos_weight=neg_pos_ratio, **config.XGBOOST_PARAMS)),
            True,
        ),
    }


def best_f1_threshold(pipe, X, y, cv) -> float:
    """F1-optimal threshold from out-of-fold probabilities (never uses the test set)."""
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y, proba)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def main():
    X_train, _, y_train, _ = load_train_test()
    neg_pos_ratio = (y_train == 0).sum() / (y_train == 1).sum()
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    print(f"Train: {X_train.shape}, churn rate {y_train.mean():.1%}, neg/pos ratio {neg_pos_ratio:.2f}\n")

    models = get_models(neg_pos_ratio)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, (pipe, tune_threshold) in models.items():
        threshold = best_f1_threshold(pipe, X_train, y_train, cv) if tune_threshold else 0.5
        pipe.fit(X_train, y_train)
        joblib.dump({"pipeline": pipe, "threshold": threshold}, config.MODELS_DIR / f"{name}.joblib")
        print(f"Saved models/{name}.joblib  (threshold = {threshold:.3f})")


if __name__ == "__main__":
    main()
