# Model Card: Malligai Fibernet Churn Prediction

## 1. What the model does
Predicts whether a customer may churn next month. It is a decision-support tool for prioritising voluntary retention calls, not an automated decision-maker.

## 2. Data
The cleaned dataset contains 600 customers and 8 permitted features. The target is churned. Customer ID, area, area_type and final_bill_raised are excluded from the production feature set. A stratified 75/25 split with random_state=42 is used. Numeric imputation, scaling and categorical encoding are fitted inside the pipeline on training data only.

## 3. Results
| Model | Accuracy | Precision | Recall | F1 | Confusion [ [TN,FP], [FN,TP] ] |
|---|---:|---:|---:|---:|---|
| baseline | 0.733 | 0.0 | 0.0 | 0.0 | [[110, 0], [40, 0]] |\n| logistic | 0.8 | 0.75 | 0.375 | 0.5 | [[105, 5], [25, 15]] |\n| logistic_balanced | 0.68 | 0.429 | 0.6 | 0.5 | [[78, 32], [16, 24]] |\n| tree | 0.747 | 0.571 | 0.2 | 0.296 | [[104, 6], [32, 8]] |\n| leakage | 0.993 | 1.0 | 0.975 | 0.987 | [[110, 0], [1, 39]] |\n
## 4. Fairness check
Recall and churn rates are compared across Rural and Urban groups for monitoring only. Differences can arise from sample size, feature quality or different patterns in the data even when location is not a model input. MFN should investigate data quality, gather representative feedback and review group performance regularly before operational use.

## 5. Limitations and safe use
The dataset is small and fictional, and historical patterns may not continue. Predictions are uncertain and must be reviewed by staff. Do not deny service, change prices, rank service quality or make eligibility decisions automatically. Do not use location or protected attributes to target customers. Validate on newer real-world data and monitor errors before deployment.
