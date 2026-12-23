"""Chronological calibration, cost-based decisions and final evaluation."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.evaluation import evaluate
from src.features import INPUTS, TYPES, TRAIN_END, VALID_END

STOP_END, CAL_END = 555, 593
FN_COST = 10  # Illustrative cost units per missed case. One false alert costs 1.


def validation_windows(valid):
    if not valid.step.between(TRAIN_END + 1, VALID_END).all():
        raise ValueError("Expected validation rows only")
    return (valid[valid.step <= STOP_END],
            valid[valid.step.between(STOP_END + 1, CAL_END)],
            valid[valid.step > CAL_END])


def load_holdout(path):
    chunks = pd.read_csv(path, usecols=[*INPUTS, "isFraud"], chunksize=250_000)
    return pd.concat((c[c.type.isin(TYPES) & c.step.gt(VALID_END)] for c in chunks),
                     ignore_index=True)


def cost_curve(y, scores, fn_cost=FN_COST):
    """One point per distinct score, plus the no-alert decision."""
    y, s = np.asarray(y), np.asarray(scores, dtype=float)
    if (y.ndim != 1 or y.shape != s.shape or not len(y) or not np.isin(y, [0, 1]).all()
            or not np.isfinite(s).all() or (s < 0).any() or (s > 1).any() or fn_cost <= 0):
        raise ValueError("Expected binary labels, finite scores in [0,1] and positive cost")
    order = np.argsort(-s)
    s, y = s[order], y[order]
    ends = np.flatnonzero(np.r_[s[:-1] != s[1:], True])
    tp = np.r_[0, y.cumsum()[ends]]
    fp = np.r_[0, ends + 1] - tp
    fn = y.sum() - tp
    return pd.DataFrame(dict(threshold=np.r_[np.nextafter(1., 2.), s[ends]],
                             fp=fp, fn=fn, cost=fp + fn_cost * fn))


def margin(pipe, rows):
    data = pipe["prep"].transform(rows[list(INPUTS)])
    model = pipe["model"]
    if hasattr(model, "decision_function"):
        return model.decision_function(data)
    return model.predict(data, output_margin=True).astype(float)


@dataclass
class Decision:
    name: str
    pipeline: object
    sigmoid: LogisticRegression
    threshold: float

    def score(self, rows):
        z = margin(self.pipeline, rows)
        return self.sigmoid.predict_proba(z[:, None])[:, 1]

    def predict(self, rows):
        return self.score(rows) >= self.threshold


def metrics(rows, scores, threshold):
    y = rows.isFraud
    result = evaluate(y, rows.amount, scores=scores, threshold=threshold)
    result["threshold"] = result.pop("provisional_threshold")
    result.update(cost=result["fp"] + FN_COST * result["fn"],
                  brier=brier_score_loss(y, scores), logloss=log_loss(y, scores))
    return result


def fit_decision(name, pipe, calibration, selection):
    """Fit an unweighted sigmoid on margins, then choose the highest minimum-cost cutoff."""
    z = margin(pipe, calibration)
    sigmoid = LogisticRegression(max_iter=300).fit(z[:, None], calibration.isFraud)
    decision = Decision(name, pipe, sigmoid, .5)
    raw = expit(margin(pipe, selection))
    scores = decision.score(selection)
    curve = cost_curve(selection.isFraud, scores)
    decision.threshold = float(curve.loc[curve.cost.idxmin(), "threshold"])
    report = metrics(selection, scores, decision.threshold)
    report.update(raw_brier=brier_score_loss(selection.isFraud, raw),
                  raw_logloss=log_loss(selection.isFraud, raw),
                  cost_at_half=metrics(selection, scores, .5)["cost"])
    return decision, report, curve, raw, scores


def winner(reports):
    return min(reports, key=lambda k: (reports[k]["cost"], reports[k]["logloss"], k))
