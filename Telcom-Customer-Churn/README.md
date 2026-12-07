# Telco Customer Churn Prediction

**Github Project 1 · BBDA AI Engineering Bootcamp**

An end-to-end Machine Learning pipeline that predicts which telecom customers are likely to leave (**churn**). It compares Logistic Regression, Random Forest and XGBoost against a simple baseline and explains what drives churn.

## Team
| Member | GitHub |
|---|---|
| Danai | [@DSkarlatou](https://github.com/DSkarlatou) |
| Thomas | |
| Vassilis Karlis | [@bs1993](https://github.com/bs1993) |

## Problem & dataset
- **Dataset:** [Telco Customer Churn (Kaggle / IBM)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers × 21 columns (demographics, subscribed services, contract, billing).
- **Target:** `Churn`, whether the customer left within the last month (Yes / No).
- **Task:** binary classification with **class imbalance** (26.6% churners).
- **Data quality issues:** `TotalCharges` stored as text, with 11 hidden blanks (brand-new customers, `tenure = 0`, none churned). These rows are **dropped**, leaving **7,032 customers**. Many columns are categorical and the target is imbalanced.

## Success criteria
| Criterion | Result | |
|---|---|---|
| Test ROC-AUC > 0.80 | **0.840** | ✅ |
| Test F1 (churn class) > 0.60 | **0.618** | ✅ |
| Final model at least as good as the Logistic Regression baseline | 0.840 vs 0.836 ROC-AUC · recall 0.807 vs 0.575 | ✅ |

## Approach
```mermaid
flowchart LR
    A[Raw CSV] --> B[Cleaning<br/>drop 11 blank rows]
    B --> C[Stratified split<br/>80% train / 20% test]
    C --> D[Feature engineering<br/>+ merge redundant categories]
    D --> E[Scaling + One-Hot<br/>31 model inputs]
    E --> F[Model + class weights<br/>LR / RF / XGBoost]
    F --> G[Threshold tuning<br/>out-of-fold]
    G --> H[Test evaluation<br/>+ SHAP]
```

All model comparisons use **5-fold stratified cross-validation on the training set**. The test set is used **only once**, at the end.

| # | Experiment | Result |
|---|---|---|
| 1 | Default Logistic Regression vs Random Forest vs XGBoost | Logistic Regression best untuned (CV ROC-AUC 0.846) |
| 2 | Class imbalance: none vs class weights vs SMOTE | **Class weights win for all three models**: recall ~0.52 → ~0.80 |
| 3 | Original vs engineered features | No consistent gain; kept for simplicity (45 → 31 inputs) |
| 4 | Tuning: GridSearch (LR), RandomizedSearch (RF), Optuna (XGBoost) | XGBoost 0.851 · RF 0.849 · LR 0.847 CV ROC-AUC |
| 5 | Decision threshold (F1-optimal, out-of-fold) | ~0.50–0.57, small extra gain |

## Results (test set, 1,407 customers)
| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression (baseline, default) | 0.500 | 0.805 | 0.650 | 0.575 | 0.610 | 0.836 | 0.623 |
| Logistic Regression (tuned) | 0.569 | 0.749 | 0.520 | 0.741 | 0.611 | 0.833 | 0.616 |
| Random Forest (tuned) | 0.559 | 0.761 | 0.536 | 0.759 | 0.628 | 0.837 | 0.643 |
| **XGBoost (tuned)** | **0.503** | 0.735 | 0.501 | **0.807** | 0.618 | **0.840** | **0.650** |

![Confusion matrices](documentation/figures/confusion_matrices.png)

<p align="center">
  <img src="documentation/figures/roc_curves.png" width="45%">
  <img src="documentation/figures/shap_summary.png" width="50%">
</p>

## Model choice
The final model is **XGBoost** (200 shallow trees of depth 3, learning rate 0.037, subsampling and regularisation), trained with **class weights** (`scale_pos_weight` = 2.76).
- It was chosen by **cross-validation** (best CV ROC-AUC, 0.851), **not** by looking at the test set.
- It has the best test ROC-AUC and PR-AUC and the highest recall: it finds **302 of 374 churners (4 out of 5)**, against 215 for the baseline.
- **Honest note:** the three models are very close. Random Forest even has a slightly higher test F1 (0.628) because it raises fewer false alarms. Most of the improvement over the baseline comes from **class weighting**, not from the model type.

## Key findings
- **Churn drivers** (EDA and SHAP agree): month-to-month contract (43% churn vs 3% on two-year), short tenure (48% in the first year), fiber optic internet (42%), electronic check payment (45%), no OnlineSecurity / TechSupport, high monthly charges.
- **Loyalty signals:** two-year contracts, long tenure, many add-on services (5% churn with all 6 vs 52% with none).
- **Did not help:** SMOTE (class weights were better and simpler) and the engineered features.

## Project structure
```
├── data/                  # raw & cleaned CSV (git-ignored, see data/README.md)
├── notebooks/
│   └── VS_Telco_Churn_End_to_End.ipynb   # EDA, experiments, evaluation, SHAP
├── src/
│   ├── config.py          # paths, columns, tuned hyperparameters
│   ├── preprocess.py      # loading, cleaning, feature engineering, encoding & scaling
│   ├── train.py           # trains baseline + 3 tuned models, picks thresholds, saves to models/
│   └── evaluate.py        # test metrics, confusion matrices, ROC/PR curves, SHAP
├── models/                # saved models (git-ignored)
├── documentation/
│   ├── pipeline.md        # pipeline flowchart
│   ├── results.md         # test results table (generated by evaluate.py)
│   └── figures/           # plots (generated by evaluate.py)
├── requirements.txt
└── README.md
```

## How to run
```bash
git clone https://github.com/DSkarlatou/Telcom-Customer-Churn.git
cd Telcom-Customer-Churn
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.preprocess           # downloads the data if missing, cleans it
python -m src.train                # trains the 4 models (~20 s), saves them to models/
python -m src.evaluate             # test metrics + plots in documentation/
```
The CSV is downloaded automatically from Kaggle with `kagglehub` if it is not in `data/`. You can also download it manually (see [`data/README.md`](data/README.md)).

The **notebook** contains the full analysis: EDA, all experiments including the hyperparameter search, the final evaluation and SHAP. The `src/` scripts reproduce the final models with the tuned hyperparameters and give exactly the same test results.
