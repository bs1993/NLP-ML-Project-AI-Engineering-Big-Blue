# Pipeline overview

```mermaid
flowchart TD
    A[Raw CSV<br/>7,043 × 21] --> B[clean_data<br/>strip text, TotalCharges to numeric,<br/>drop 11 blank rows, SeniorCitizen to Yes/No]
    B --> C[get_features_target<br/>X: 19 columns, y: churn 1 / 0]
    C --> D[Stratified split<br/>train 5,625 / test 1,407]

    subgraph Pipeline [Model pipeline: fitted on training data only]
        E[add_features<br/>num_addons, is_new_customer, is_month_to_month,<br/>avg_monthly_spend, charges_vs_avg<br/>+ merge 'No internet/phone service' to 'No']
        F[ColumnTransformer<br/>StandardScaler for numeric<br/>OneHotEncoder for text<br/>31 model inputs]
        G[Model with class weights<br/>Logistic Regression / Random Forest / XGBoost]
        E --> F --> G
    end

    D --> E
    G --> H[Decision threshold<br/>F1-optimal on out-of-fold predictions]
    H --> I[Test evaluation<br/>metrics, confusion matrix, ROC / PR curves]
    I --> J[SHAP explanation]
```

| Step | Code |
|---|---|
| Cleaning, features, preprocessing | `src/preprocess.py` |
| Training, threshold, saving | `src/train.py` |
| Test metrics and plots | `src/evaluate.py` |
| Hyperparameters | `src/config.py` |
| Full analysis and experiments | `notebooks/VS_Telco_Churn_End_to_End.ipynb` |
