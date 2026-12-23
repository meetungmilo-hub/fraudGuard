"""Phase 3 candidates. All public prediction pipelines accept raw PaySim inputs."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import INPUTS, TRAIN_END, VALID_END, build_features, development_split

SEED = 42
NUMERIC = [*INPUTS[2:], "is_sender_zero", "is_receiver_zero", "amount_ratio",
           "expected_remaining", "is_full_balance", "hour_of_day", "log_amount"]
BALANCES = list(INPUTS[3:])


def load_data(path):
    chunks = pd.read_csv(path, usecols=[*INPUTS, "isFraud"], chunksize=250_000)
    parts = [development_split(chunk) for chunk in chunks]
    return tuple(pd.concat(group, ignore_index=True) for group in zip(*parts))


class TransactionFeatures(TransformerMixin, BaseEstimator):
    """Impute missing balances before deriving ratios. Require amount, type and step."""
    def fit(self, X, y=None):
        if X[BALANCES].isna().all().any():
            raise ValueError("Cannot estimate a missing balance column")
        self.imputer_ = SimpleImputer(strategy="median").fit(X[BALANCES])
        return self

    def transform(self, X):
        raw = X.loc[:, list(INPUTS)].copy()
        raw[BALANCES] = self.imputer_.transform(raw[BALANCES])
        features = build_features(raw)
        out = features[NUMERIC].astype("float64")
        if not np.isfinite(out.to_numpy()).all():
            raise ValueError("Non-finite features")
        out["type"] = features.type.astype("string")
        return out


def preprocessing(scale):
    encoder = ColumnTransformer([
        ("numeric", StandardScaler() if scale else "passthrough", NUMERIC),
        ("type", OneHotEncoder(drop="if_binary", sparse_output=False,
                              categories=[["CASH_OUT", "TRANSFER"]]), ["type"]),
    ], verbose_feature_names_out=False)
    return Pipeline([("features", TransactionFeatures()), ("encode", encoder)])


def candidates(train, valid):
    # Serving the selected logistic pipeline only needs TransactionFeatures.
    from xgboost import XGBClassifier

    X, y = train[list(INPUTS)], train.isFraud
    for weight in (None, "balanced"):
        model = LogisticRegression(class_weight=weight, random_state=SEED, max_iter=300)
        pipe = Pipeline([("prep", preprocessing(True)), ("model", model)])
        yield f"LR_{weight or 'plain'}", pipe.fit(X, y)

    prep = preprocessing(False)
    data = prep.fit_transform(X)
    check = prep.transform(valid[list(INPUTS)])
    model = XGBClassifier(objective="binary:logistic", n_estimators=100, max_depth=4,
                          learning_rate=.12, tree_method="hist", n_jobs=4, random_state=SEED,
                          scale_pos_weight=float(y.eq(0).sum() / y.eq(1).sum()),
                          eval_metric="aucpr", early_stopping_rounds=10)
    model.fit(data, y, eval_set=[(check, valid.isFraud)], verbose=False)
    yield "XGBoost", Pipeline([("prep", prep), ("model", model)])


def feature_names(pipe):
    return list(pipe["prep"]["encode"].get_feature_names_out())


def save_candidate(folder, name, pipe, metrics):
    path = Path(folder) / f"{name}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(pipeline=pipe, version=f"phase3-v1-{name}", inputs=INPUTS,
                     features=feature_names(pipe), dtype="float64",
                     config=pipe["model"].get_params(), split=(TRAIN_END, VALID_END),
                     validation=metrics), path)
    return path
