# AI-assisted (ChatGPT): review, understand and verify this code before submission.
"""Train and evaluate churn models without preprocessing leakage."""
import json
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from prep import load_raw, clean_customers

NUMERIC = ["tenure_months", "monthly_fee", "avg_speed_mbps", "outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    return train_test_split(df[features], df[TARGET], test_size=0.25, stratify=df[TARGET], random_state=42)


def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    pre = ColumnTransformer([("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric), ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])
    return Pipeline([("preprocessor", pre), ("model", model)])


def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    return {"accuracy": round(accuracy_score(y_test, pred), 3), "precision": round(precision_score(y_test, pred, zero_division=0), 3), "recall": round(recall_score(y_test, pred, zero_division=0), 3), "f1": round(f1_score(y_test, pred, zero_division=0), 3), "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist()}


def group_report(y_true, y_pred, groups):
    frame = pd.DataFrame({"actual": list(y_true), "predicted": list(y_pred), "group": list(groups)})
    rows = []
    for group, part in frame.groupby("group", sort=True):
        positives = int(part.actual.sum())
        tp = int(((part.actual == 1) & (part.predicted == 1)).sum())
        rows.append({"group": group, "customers": len(part), "actual_churn_pct": round(part.actual.mean()*100, 1), "predicted_churn_pct": round(part.predicted.mean()*100, 1), "recall": round(tp/positives, 3) if positives else 0.0})
    return pd.DataFrame(rows).set_index("group")


def main():
    df = clean_customers(load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df)
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }
    results = {}
    fitted = {}
    for name, model in models.items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        fitted[name] = pipe
        results[name] = evaluate(pipe, X_test, y_test)
        print(f"{name}: {results[name]}")
    cv = cross_val_score(build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced")), X_train, y_train, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), scoring="f1")
    print(f"logistic_balanced 5-fold CV F1: {cv.mean():.3f} ± {cv.std():.3f}")
    leakage_features = FEATURES + ["final_bill_raised"]
    Xtr, Xte, ytr, yte = train_test_split(df[leakage_features], df[TARGET], test_size=0.25, stratify=df[TARGET], random_state=42)
    leak_pipe = build_pipeline(LogisticRegression(max_iter=1000), categorical=CATEGORICAL+["final_bill_raised"]).fit(Xtr, ytr)
    results["leakage"] = evaluate(leak_pipe, Xte, yte)
    print(f"leakage: {results['leakage']}")
    balanced_pred = fitted["logistic_balanced"].predict(X_test)
    print("Group report (logistic_balanced):")
    print(group_report(y_test, balanced_pred, df.loc[X_test.index, "area_type"]).to_string())
    Path("out").mkdir(exist_ok=True)
    Path("out/metrics.json").write_text(json.dumps(results, indent=2))
    # Results are generated from this run, not manually entered.
    card = f'''# Model Card: Malligai Fibernet Churn Prediction\n\n## 1. What the model does\nPredicts whether a customer may churn next month. It is a decision-support tool for prioritising voluntary retention calls, not an automated decision-maker.\n\n## 2. Data\nThe cleaned dataset contains {len(df)} customers and {len(FEATURES)} permitted features. The target is churned. Customer ID, area, area_type and final_bill_raised are excluded from the production feature set. A stratified 75/25 split with random_state=42 is used. Numeric imputation, scaling and categorical encoding are fitted inside the pipeline on training data only.\n\n## 3. Results\n| Model | Accuracy | Precision | Recall | F1 | Confusion [ [TN,FP], [FN,TP] ] |\n|---|---:|---:|---:|---:|---|\n'''
    for n, m in results.items():
        card += f"| {n} | {m['accuracy']} | {m['precision']} | {m['recall']} | {m['f1']} | {m['confusion']} |\\n"
    card += '''\n## 4. Fairness check\nRecall and churn rates are compared across Rural and Urban groups for monitoring only. Differences can arise from sample size, feature quality or different patterns in the data even when location is not a model input. MFN should investigate data quality, gather representative feedback and review group performance regularly before operational use.\n\n## 5. Limitations and safe use\nThe dataset is small and fictional, and historical patterns may not continue. Predictions are uncertain and must be reviewed by staff. Do not deny service, change prices, rank service quality or make eligibility decisions automatically. Do not use location or protected attributes to target customers. Validate on newer real-world data and monitor errors before deployment.\n'''
    Path("MODEL_CARD.md").write_text(card)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
