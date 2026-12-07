"""Evaluate the saved models on the held-out test set and save metrics + plots.

Outputs:
    documentation/results.md                    results table (markdown)
    documentation/figures/confusion_matrices.png
    documentation/figures/roc_curves.png
    documentation/figures/pr_curves.png
    documentation/figures/shap_summary.png      SHAP explanation of the final model

Usage (from the project root, after `python -m src.train`):
    python -m src.evaluate
"""
import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, classification_report,
                             f1_score, precision_score, recall_score, roc_auc_score)

from src import config
from src.preprocess import load_train_test

DISPLAY_NAMES = {
    config.BASELINE_NAME: "Logistic Regression (baseline, default)",
    "logreg_tuned": "Logistic Regression (tuned)",
    "random_forest_tuned": "Random Forest (tuned)",
    "xgboost_tuned": "XGBoost (tuned)",
}


def compute_metrics(y_true, y_proba, threshold=0.5) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
    }


def load_models() -> dict:
    models = {}
    for key in DISPLAY_NAMES:
        path = config.MODELS_DIR / f"{key}.joblib"
        if not path.exists():
            raise SystemExit(f"{path.name} not found. Run `python -m src.train` first.")
        models[key] = joblib.load(path)
    return models


def plot_curves(y_test, probas):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for key, proba in probas.items():
        RocCurveDisplay.from_predictions(y_test, proba, name=DISPLAY_NAMES[key], ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_test, proba, name=DISPLAY_NAMES[key], ax=axes[1])
    axes[0].plot([0, 1], [0, 1], "k--", label="Random")
    axes[0].set_title("ROC curve (test set)")
    axes[0].legend(fontsize=8)
    axes[1].axhline(y_test.mean(), color="k", ls="--", label="Random")
    axes[1].set_title("Precision-Recall curve (test set)")
    axes[1].legend(fontsize=8)
    for ax, name in zip(axes, ["roc_curves.png", "pr_curves.png"]):
        extent = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(config.FIGURES_DIR / name, bbox_inches=extent.expanded(1.02, 1.02), dpi=120)
    plt.close(fig)


def plot_confusion_matrices(y_test, probas, thresholds):
    fig, axes = plt.subplots(1, len(probas), figsize=(5 * len(probas), 4.5))
    for ax, (key, proba) in zip(axes, probas.items()):
        y_pred = (proba >= thresholds[key]).astype(int)
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["Stay", "Churn"],
                                                cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(f"{DISPLAY_NAMES[key]}\n(threshold {thresholds[key]:.2f})", fontsize=10)
    plt.tight_layout()
    fig.savefig(config.FIGURES_DIR / "confusion_matrices.png", dpi=120)
    plt.close(fig)


def plot_shap(final, X_test):
    """SHAP beeswarm for the final (tree-based) model."""
    import shap
    from imblearn.pipeline import Pipeline

    pipe = final["pipeline"]
    prep = Pipeline(pipe.steps[:-1])
    X_prep = pd.DataFrame(prep.transform(X_test),
                          columns=pipe.named_steps["preprocess"].get_feature_names_out())
    shap_values = shap.TreeExplainer(pipe.named_steps["model"])(X_prep)
    if shap_values.values.ndim == 3:          # Random Forest: one set per class
        shap_values = shap_values[:, :, 1]
    plt.figure()
    shap.plots.beeswarm(shap_values, max_display=15, show=False)
    plt.title(f"SHAP: impact on churn prediction ({DISPLAY_NAMES[config.FINAL_MODEL_NAME]})")
    plt.savefig(config.FIGURES_DIR / "shap_summary.png", bbox_inches="tight", dpi=120)
    plt.close("all")


def write_results(table: pd.DataFrame):
    lines = ["# Test set results", "",
             f"Test set: {config.TEST_SIZE:.0%} stratified hold-out. "
             f"Final model: **{DISPLAY_NAMES[config.FINAL_MODEL_NAME]}**.", "",
             "| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in table.iterrows():
        bold = "**" if name == DISPLAY_NAMES[config.FINAL_MODEL_NAME] else ""
        lines.append(f"| {bold}{name}{bold} | {r.threshold:.3f} | {r.accuracy:.3f} | {r.precision:.3f} | "
                     f"{r.recall:.3f} | {r.f1:.3f} | {r.roc_auc:.3f} | {r.pr_auc:.3f} |")
    config.RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    _, X_test, _, y_test = load_train_test()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    models = load_models()
    probas = {k: m["pipeline"].predict_proba(X_test)[:, 1] for k, m in models.items()}
    thresholds = {k: m["threshold"] for k, m in models.items()}

    table = pd.DataFrame({DISPLAY_NAMES[k]: compute_metrics(y_test, probas[k], thresholds[k])
                          for k in models}).T
    print(table.round(3).to_string(), "\n")

    final_key = config.FINAL_MODEL_NAME
    y_pred = (probas[final_key] >= thresholds[final_key]).astype(int)
    print(f"Final model: {DISPLAY_NAMES[final_key]} (threshold {thresholds[final_key]:.3f})")
    print(classification_report(y_test, y_pred, target_names=["Stay", "Churn"], digits=3))

    plot_confusion_matrices(y_test, probas, thresholds)
    plot_curves(y_test, probas)
    plot_shap(models[final_key], X_test)
    write_results(table)
    print(f"Saved results to {config.RESULTS_PATH.relative_to(config.ROOT_DIR)} "
          f"and plots to {config.FIGURES_DIR.relative_to(config.ROOT_DIR)}/")


if __name__ == "__main__":
    matplotlib.use("Agg")   # save plots to files without opening windows
    main()
