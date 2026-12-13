"""Cost-based evaluation.

A missed defect (false negative) is far more expensive than an unnecessary
inspection (false positive). The assumed costs per wafer are:
    false positive (good wafer flagged)  ->  200 EUR
    false negative (defect missed)       -> 5000 EUR
"""
import numpy as np
from sklearn.metrics import confusion_matrix

COST_FP = 200
COST_FN = 5000
LABELS = [-1, 1]


def defect_scores(model, X) -> np.ndarray:
    """Predicted probability that a wafer is defective (+1)."""
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def evaluate(y_true, scores, threshold: float) -> dict:
    predicted = np.where(np.asarray(scores) >= threshold, 1, -1)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=LABELS).ravel()
    n = tn + fp + fn + tp
    cost = COST_FP * fp + COST_FN * fn
    return {
        "threshold": float(threshold),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "cost_eur": int(cost),
        "cost_per_wafer_eur": round(cost / n, 2),
        "accuracy": round((tn + tp) / n, 4),
        "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "specificity": round(tn / (tn + fp), 4) if tn + fp else 0.0,
        "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0,
    }


THRESHOLDS = np.round(np.linspace(0, 1, 101), 2)


def best_threshold(y_true, scores) -> dict:
    """Lowest-cost threshold; ties broken by higher recall, then fewer FPs."""
    rows = [evaluate(y_true, scores, t) for t in THRESHOLDS]
    return min(rows, key=lambda r: (r["cost_eur"], -r["recall"], r["fp"]))
