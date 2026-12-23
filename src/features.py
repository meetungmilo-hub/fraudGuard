"""Stateless PaySim features for batches or a one-row inference DataFrame."""
import numpy as np
import pandas as pd

INPUTS = ("step", "type", "amount", "oldbalanceOrg", "oldbalanceDest")
TYPES = ("TRANSFER", "CASH_OUT")
TRAIN_END, VALID_END = 520, 631


def build_features(transactions: pd.DataFrame) -> pd.DataFrame:
    x = transactions.loc[:, list(INPUTS)].copy()
    if not x["type"].isin(TYPES).all():
        raise ValueError("Only TRANSFER and CASH_OUT are supported")
    if x.isna().any().any():
        raise ValueError("Missing transaction input")
    step = x["step"]
    if not (step.ge(1) & step.mod(1).eq(0)).all():
        raise ValueError("Expected positive integer simulation steps")
    for key in INPUTS[2:]:
        values = x[key].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid {key}")
        x[key] = np.round(values, 2)
    amount, sender = x.amount, x.oldbalanceOrg
    x["is_sender_zero"] = sender.eq(0)
    x["is_receiver_zero"] = x.oldbalanceDest.eq(0)
    x["amount_ratio"] = amount / sender.mask(x.is_sender_zero, 1)
    x.loc[x.is_sender_zero, "amount_ratio"] = 0.0
    x["expected_remaining"] = (sender - amount).round(2)
    x["is_full_balance"] = amount.gt(0) & x.expected_remaining.eq(0)
    x["hour_of_day"] = ((step - 1) % 24).astype(int)
    x["log_amount"] = np.log1p(amount)
    return x


def development_split(df):
    scoped = df.type.isin(TYPES)
    return (df.loc[scoped & df.step.le(TRAIN_END)],
            df.loc[scoped & df.step.between(TRAIN_END + 1, VALID_END)])


def rules(x):
    full = x.is_full_balance.astype(bool)
    return {"Full balance": full, "Full + transfer": full & x.type.eq("TRANSFER"),
            "Full + receiver zero": full & x.is_receiver_zero.astype(bool)}
