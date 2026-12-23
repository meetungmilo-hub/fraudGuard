"""Validation metrics. Binary rules have no ranking metrics."""
from time import perf_counter

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)


def evaluate(y, amount, *, scores=None, flags=None, threshold=.5):
    if (scores is None) == (flags is None):
        raise ValueError("Supply either scores or binary flags")
    pred = np.asarray(scores) >= threshold if scores is not None else np.asarray(flags)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    fraud = np.asarray(y) == 1
    money = np.asarray(amount)[fraud]
    result = dict(precision=p, recall=r, f1=f, tn=tn, fp=fp, fn=fn, tp=tp,
                  fpr=fp/(fp+tn) if fp+tn else np.nan,
                  amount_recall=money[np.asarray(pred[fraud], bool)].sum()/money.sum()
                  if money.sum() else np.nan)
    if scores is not None:
        result.update(provisional_threshold=threshold, ap=average_precision_score(y, scores),
                      roc_auc=roc_auc_score(y, scores))
    return result


def latency_ms(predict, rows, repeats=30):
    """Warm median wall time for one transaction, including feature construction."""
    sample = rows.iloc[[0]]
    predict(sample)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        predict(sample)
        times.append((perf_counter() - start) * 1000)
    return np.median(times)
