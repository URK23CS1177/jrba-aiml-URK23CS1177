# AI-assisted (ChatGPT): review, understand and verify this code before submission.
"""TF-IDF and Naive Bayes classifier for support tickets."""
import re
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_text_model():
    return Pipeline([("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))), ("nb", MultinomialNB(alpha=0.1))])


def train_and_evaluate(df):
    X_train, X_test, y_train, y_test = train_test_split(df["text"], df["category"], test_size=0.25, stratify=df["category"], random_state=42)
    model = build_text_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {"accuracy": round(accuracy_score(y_test, pred), 3), "macro_f1": round(f1_score(y_test, pred, average="macro"), 3), "confusion": confusion_matrix(y_test, pred, labels=CATEGORIES).tolist()}
    return model, metrics, X_test, y_test


def top_words(model, category, n=5):
    words = model.named_steps["tfidf"].get_feature_names_out()
    idx = list(model.named_steps["nb"].classes_).index(category)
    probs = model.named_steps["nb"].feature_log_prob_[idx]
    ordered = sorted(zip(words, probs), key=lambda pair: (-pair[1], pair[0]))
    return [word for word, _ in ordered[:n]]


def predict_ticket(model, text, min_confidence=0.5):
    probabilities = model.predict_proba([text])[0]
    idx = int(probabilities.argmax())
    probability = round(float(probabilities[idx]), 2)
    category = str(model.classes_[idx])
    if probability < min_confidence:
        category = "needs_human"
    return category, probability


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1
    df = pd.read_csv("data/tickets.csv")
    model = build_text_model().fit(df["text"], df["category"])
    category, probability = predict_ticket(model, " ".join(args))
    if category == "needs_human":
        print(f"needs_human ({probability:.2f}) - send to a support agent")
    else:
        print(f"{category} ({probability:.2f})")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
