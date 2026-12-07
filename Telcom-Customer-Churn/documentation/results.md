# Test set results

Test set: 20% stratified hold-out. Final model: **XGBoost (tuned)**.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression (baseline, default) | 0.500 | 0.805 | 0.650 | 0.575 | 0.610 | 0.836 | 0.623 |
| Logistic Regression (tuned) | 0.569 | 0.749 | 0.520 | 0.741 | 0.611 | 0.833 | 0.616 |
| Random Forest (tuned) | 0.559 | 0.761 | 0.536 | 0.759 | 0.628 | 0.837 | 0.643 |
| **XGBoost (tuned)** | 0.503 | 0.735 | 0.501 | 0.807 | 0.618 | 0.840 | 0.650 |
