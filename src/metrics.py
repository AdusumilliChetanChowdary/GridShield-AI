"""One metric implementation for the UI, JSON, text and verification reports.

All stored rates are fractions in [0, 1]. Undefined denominators are None,
never a fabricated zero. Matrix rows are actual and columns are predicted.
"""
from __future__ import annotations

import math
import numpy as np

LABELS = ["normal", "invalid", "malicious"]


def percentage(value, decimals=2):
    if value is None:
        return "N/A"
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("A metric must be a finite fraction between 0 and 1.")
    # A nonzero small rate must never disappear behind a rounded zero.
    if 0 < value * 100 < 0.5 * 10 ** (-decimals):
        return f"<{10 ** (-decimals):.{decimals}f}%"
    return f"{value * 100:.{decimals}f}%"


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def wilson_interval(successes, total, z=1.959963984540054):
    if total == 0:
        return {"low": None, "high": None}
    p = successes / total
    d = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / d
    radius = z * math.sqrt(p * (1-p) / total + z*z / (4*total*total)) / d
    return {"low": max(0.0, centre-radius), "high": min(1.0, centre+radius)}


def binary_from_counts(tp, tn, fp, fn):
    if any(isinstance(x, bool) or int(x) != x or x < 0 for x in (tp, tn, fp, fn)):
        raise ValueError("Confusion counts must be nonnegative integers.")
    tp, tn, fp, fn = map(int, (tp, tn, fp, fn))
    n = tp + tn + fp + fn
    result = dict(rows=n, tp=tp, tn=tn, fp=fp, fn=fn,
                  accuracy=divide(tp+tn, n), precision=divide(tp, tp+fp),
                  recall=divide(tp, tp+fn), f1=divide(2*tp, 2*tp+fp+fn),
                  fpr=divide(fp, fp+tn), fnr=divide(fn, fn+tp))
    result["ci95"] = {
        "accuracy": wilson_interval(tp+tn, n),
        "precision": wilson_interval(tp, tp+fp),
        "recall": wilson_interval(tp, tp+fn),
        "fpr": wilson_interval(fp, fp+tn),
        "fnr": wilson_interval(fn, fn+tp),
    }
    result["fpr_denominator"] = fp + tn
    result["fnr_denominator"] = fn + tp
    return result


def binary_metrics(actual, predicted, positive_labels):
    actual, predicted = list(actual), list(predicted)
    if len(actual) != len(predicted) or not actual:
        raise ValueError("Aligned nonempty actual and predicted labels are required.")
    if not set(actual + predicted).issubset(LABELS):
        raise ValueError("Unexpected security class in predictions.")
    a = np.isin(actual, list(positive_labels))
    p = np.isin(predicted, list(positive_labels))
    return binary_from_counts(int((a & p).sum()), int((~a & ~p).sum()),
                              int((~a & p).sum()), int((a & ~p).sum()))


def classification_metrics(actual, predicted):
    actual, predicted = list(actual), list(predicted)
    if len(actual) != len(predicted) or not actual:
        raise ValueError("Aligned nonempty actual and predicted labels are required.")
    if not set(actual + predicted).issubset(LABELS):
        raise ValueError("Unexpected security class in predictions.")
    cm = np.zeros((3, 3), dtype=int)
    for a, p in zip(actual, predicted):
        cm[LABELS.index(a), LABELS.index(p)] += 1
    n = int(cm.sum())
    per_class = {}
    for k, label in enumerate(LABELS):
        tp = int(cm[k,k]); fn = int(cm[k,:].sum())-tp; fp = int(cm[:,k].sum())-tp
        per_class[label] = binary_from_counts(tp, n-tp-fn-fp, fp, fn)
        per_class[label]["support"] = tp+fn
    correct = int(np.trace(cm))
    result = {"accuracy": correct/n, "error_count": n-correct,
              "accuracy_ci95": wilson_interval(correct, n),
              "per_class_metrics": per_class, "confusion_matrix": cm.tolist(),
              "confusion_matrix_labels": LABELS,
              "per_class_rates": {k:{x:v[x] for x in ("fpr","fnr")} for k,v in per_class.items()}}
    for key in ("precision", "recall", "f1", "fpr", "fnr"):
        values = [per_class[label][key] for label in LABELS]
        result[key+"_macro"] = None if any(v is None for v in values) else sum(values)/3
    result["binary_tasks"] = {
        "unsafe_vs_normal": {
            **binary_metrics(actual, predicted, {"invalid", "malicious"}),
            "positive_class": "invalid or malicious", "negative_class": "normal",
            "meaning": "Reject/block versus allow. FNR means unsafe input allowed."},
        "malicious_vs_rest": {
            **binary_metrics(actual, predicted, {"malicious"}),
            "positive_class": "malicious", "negative_class": "normal or invalid",
            "meaning": "Malicious-label detection. A malicious input rejected as invalid is an FN here, but is not allowed."},
        "paper_normal_positive": {
            **binary_metrics(actual, predicted, {"normal"}),
            "positive_class": "normal", "negative_class": "invalid or malicious",
            "meaning": "Matches the paper's reported counts. Its prose uses inconsistent attack terminology."},
    }
    return result


def cluster_accuracy_interval(actual, predicted, groups, seed=42, repeats=2000):
    """Bootstrap whole normalized-command families, preserving row weighting.

    This accounts for repeated command forms, not every possible dependency.
    It cannot establish real-world generalization from synthetic data.
    """
    families = {}
    for a, p, g in zip(actual, predicted, groups):
        value = families.setdefault(g, [0, 0])
        value[0] += int(a == p); value[1] += 1
    values = np.asarray(list(families.values()), dtype=float)
    if len(values) < 2:
        return {"low": None, "high": None, "groups": len(values)}
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(repeats):
        draw = values[rng.integers(0, len(values), size=len(values))].sum(axis=0)
        scores.append(draw[0] / draw[1])
    lo, hi = np.quantile(scores, [0.025, 0.975])
    return {"low": float(lo), "high": float(hi), "groups": len(values),
            "seed": seed, "bootstrap_repeats": repeats,
            "method": "normalized-command cluster bootstrap; can degenerate when all observed groups are correct"}
