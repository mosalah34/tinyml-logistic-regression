"""Small metric helpers used by the demo and the tests."""

from __future__ import annotations

import math
from typing import Dict, Sequence


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("accuracy of an empty set is undefined")
    hits = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return hits / len(y_true)


def confusion_counts(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, int]:
    """Counts for the positive class, keyed as tn / fp / fn / tp."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    tn = fp = fn = tp = 0
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            tp += 1
        elif t == 1 and p == 0:
            fn += 1
        elif t == 0 and p == 1:
            fp += 1
        else:
            tn += 1
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def precision(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    c = confusion_counts(y_true, y_pred)
    denom = c["tp"] + c["fp"]
    return c["tp"] / denom if denom else 0.0


def recall(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    c = confusion_counts(y_true, y_pred)
    denom = c["tp"] + c["fn"]
    return c["tp"] / denom if denom else 0.0


def log_loss(y_true: Sequence[int], proba: Sequence[float], eps: float = 1e-12) -> float:
    """Mean binary cross entropy."""
    if len(y_true) != len(proba):
        raise ValueError("y_true and proba must have the same length")
    if not y_true:
        raise ValueError("log loss of an empty set is undefined")
    total = 0.0
    for t, p in zip(y_true, proba):
        p = min(max(float(p), eps), 1.0 - eps)
        total += -(t * math.log(p) + (1 - t) * math.log(1.0 - p))
    return total / len(y_true)
