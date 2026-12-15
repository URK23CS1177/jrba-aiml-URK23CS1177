# AI-assisted (ChatGPT): review, understand and verify this code before submission.
"""Customer-data cleaning and exploratory analysis for Malligai Fibernet."""
import sys
from pathlib import Path
import re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLUMNS = ["customer_id", "area", "area_type", "plan", "monthly_fee", "tenure_months", "avg_speed_mbps", "outages_last_3m", "support_calls_last_3m", "late_payments_last_6m", "payment_mode", "final_bill_raised", "churned"]
LAST_REMOVALS = {}


def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    df = raw.copy(deep=True)
    before = len(df)
    # R1
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    # R2
    for col in ["plan", "area_type"]:
        df[col] = df[col].str.title()
    # R3
    df["monthly_fee"] = pd.to_numeric(df["monthly_fee"].str.replace(r"(?i)rs", "", regex=True).str.replace(",", "", regex=False).str.strip(), errors="coerce")
    # R4
    valid = df["churned"].str.lower().isin(["yes", "no"])
    r4 = int((~valid).sum())
    df = df.loc[valid].copy()
    df["churned"] = df["churned"].str.lower().map({"yes": 1, "no": 0}).astype(int)
    # R5
    dup = df["customer_id"].duplicated(keep="first")
    r5 = int(dup.sum())
    df = df.loc[~dup].copy()
    # R6
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    bad_tenure = tenure.isna() | (tenure < 1) | (tenure % 1 != 0)
    r6 = int(bad_tenure.sum())
    df = df.loc[~bad_tenure].copy()
    df["tenure_months"] = tenure.loc[df.index].astype(int)
    # R7
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")
    # R8
    for col in ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    df = df[COLUMNS].reset_index(drop=True)
    LAST_REMOVALS.clear()
    LAST_REMOVALS.update({"R4": r4, "R5": r5, "R6": r6, "Total": before-len(df)})
    return df


def churn_rate_by(df, column):
    return (df.groupby(column, dropna=False)["churned"].mean().mul(100).round(1)).sort_index()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    path = args[0] if args else "data/customers.csv"
    raw = load_raw(path)
    clean = clean_customers(raw)
    Path("out").mkdir(exist_ok=True)
    clean.to_csv("out/customers_clean.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    churn_rate_by(clean, "payment_mode").plot(kind="bar", ax=axes[0], title="Churn % by payment mode", ylabel="Churn (%)")
    churn_rate_by(clean, "support_calls_last_3m").plot(kind="bar", ax=axes[1], title="Churn % by support calls", ylabel="Churn (%)")
    fig.tight_layout(); fig.savefig("out/eda.png", dpi=150); plt.close(fig)
    # Additional report chart: churn percentage by plan.
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    churn_rate_by(clean, "plan").plot(kind="bar", ax=ax2, title="Churn % by plan", ylabel="Churn (%)")
    fig2.tight_layout(); fig2.savefig("out/churn_by_plan.png", dpi=150); plt.close(fig2)
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean()*100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
