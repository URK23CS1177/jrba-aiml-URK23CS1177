# Malligai Fibernet – AI/ML Developer JRBA

A small, reproducible machine-learning project for customer churn analysis and support-ticket triage.

## Setup

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Commands

| Command | Purpose |
|---|---|
| `python prep.py` | Clean customer data and create EDA charts |
| `python train.py` | Train, compare and evaluate churn models |
| `python tickets.py "Net not working since morning"` | Classify a support ticket or send uncertain cases to a human |

## Tests

```bash
python -m pytest -v
```

The project uses pandas, scikit-learn, matplotlib, pytest and the Python standard library. All model preprocessing is fitted on training data only.

## Repository

Replace this section with your public GitHub repository URL before submitting.
