# AI-assisted (ChatGPT): review, understand and verify this code before submission.
"""Corrected helper functions for Malligai Fibernet ML tasks."""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

LABELS = {"yes": 1, "no": 0}


def encode_labels(values):
    """Encode yes/no strings, ignoring surrounding whitespace and case."""
    return [LABELS[str(v).strip().lower()] for v in values]


def split_and_scale(X, y, test_size=0.25, seed=42):
    """Split first; fit scaling statistics on training data only."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test, scaler


def apply_threshold(probabilities, threshold=0.5):
    return [1 if p >= threshold else 0 for p in probabilities]


def confusion_counts(y_true, y_pred):
    tn = fp = fn = tp = 0
    for actual, predicted in zip(y_true, y_pred):
        if actual == 1 and predicted == 1:
            tp += 1
        elif actual == 0 and predicted == 0:
            tn += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        else:
            fn += 1
    return tn, fp, fn, tp


def precision_recall(y_true, y_pred):
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return round(precision, 3), round(recall, 3)


def f1(precision, recall):
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 3)
