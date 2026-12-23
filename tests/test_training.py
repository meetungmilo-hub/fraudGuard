import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

from src.features import INPUTS, development_split, rules
from src.training import TransactionFeatures, candidates, feature_names, save_candidate


class TrainingTests(unittest.TestCase):
    def setUp(self):
        rows = [(520, "TRANSFER", 5, 5, 0), (1, "CASH_OUT", 4, 20, 3),
                (3, "TRANSFER", 2, 0, 6), (521, "TRANSFER", 7, 7, 0),
                (631, "CASH_OUT", 3, 80, 9), (632, "TRANSFER", 8, 8, 0),
                (2, "PAYMENT", 2, 2, 0)]
        df = pd.DataFrame(rows, columns=INPUTS).assign(isFraud=[1, 0, 0, 1, 0, 1, 0])
        self.train, self.valid = development_split(df)

    def test_split(self):
        self.assertEqual(sorted(self.train.step), [1, 3, 520])
        self.assertEqual(list(self.valid.step), [521, 631])

    def test_imputation_and_rules(self):
        prep = TransactionFeatures().fit(self.train)
        x = prep.transform(self.valid.assign(oldbalanceOrg=np.nan))
        self.assertEqual(list(x.oldbalanceOrg), [5, 5])
        self.assertTrue(np.isfinite(x.drop(columns="type")).all().all())
        self.assertEqual(list(rules(x)["Full balance"]), [False, False])
        with self.assertRaises(ValueError):
            prep.transform(self.valid.assign(amount=np.nan))

    def test_schema_and_roundtrip(self):
        raw = self.valid.assign(nameOrig="A", nameDest="B", newbalanceDest=0,
                                newbalanceOrig=1, isFlaggedFraud=1)
        with tempfile.TemporaryDirectory() as folder:
            for name, pipe in candidates(self.train, self.valid):
                with self.subTest(model=name):
                    self.assertEqual(feature_names(pipe), [
                        "amount", "oldbalanceOrg", "oldbalanceDest", "is_sender_zero",
                        "is_receiver_zero", "amount_ratio", "expected_remaining",
                        "is_full_balance", "hour_of_day", "log_amount", "type_TRANSFER"])
                    z = pipe["prep"].transform(raw)
                    self.assertEqual(z.dtype, np.float64)
                    np.testing.assert_array_equal(z, pipe["prep"].transform(raw[list(INPUTS)]))
                    saved = joblib.load(save_candidate(folder, name, pipe, {"f1": 1}))
                    self.assertEqual(saved["features"], feature_names(pipe))
                    one = raw[list(reversed(INPUTS))].iloc[[0]]
                    np.testing.assert_allclose(saved["pipeline"].predict_proba(one),
                                               pipe.predict_proba(raw)[:1])
                    if name == "XGBoost":
                        self.assertEqual(saved["config"]["scale_pos_weight"], 2)
