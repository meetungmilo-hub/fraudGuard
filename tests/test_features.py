import unittest

import numpy as np
import pandas as pd

from src.features import INPUTS, build_features


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame([
            (1, "TRANSFER", .1 + .2, .3, 0), (24, "CASH_OUT", 5, 0, 2),
            (25, "TRANSFER", 0, 0, 0), (26, "CASH_OUT", 1000000, 1000000.01, 1),
            (27, "TRANSFER", 6, 4, 1)], columns=INPUTS, index=range(10, 15))

    def test_currency_and_zero_balance(self):
        x = build_features(self.rows)
        self.assertEqual(x.is_full_balance.tolist(), [True, False, False, False, False])
        self.assertEqual(x.is_sender_zero.tolist(), [False, True, True, False, False])
        self.assertEqual(x.is_receiver_zero.tolist(), [True, False, True, False, False])
        self.assertEqual(x.expected_remaining.tolist(), [0, -5, 0, .01, -2])
        np.testing.assert_allclose(x.amount_ratio, [1, 0, 0, 1000000/1000000.01, 1.5])
        np.testing.assert_allclose(x.log_amount, np.log1p(self.rows.amount))
        self.assertEqual(x.hour_of_day.tolist(), [0, 23, 0, 1, 2])

    def test_batch_matches_single_request_without_leakage(self):
        raw = self.rows.assign(isFraud=1, isFlaggedFraud=1, newbalanceOrig=0,
                               newbalanceDest=99, nameOrig="id", nameDest="id")
        before = raw.copy()
        batch = build_features(raw)
        pd.testing.assert_frame_equal(raw, before)
        pd.testing.assert_frame_equal(batch, build_features(self.rows))
        for i in range(len(raw)):
            pd.testing.assert_frame_equal(batch.iloc[[i]], build_features(raw.iloc[[i]]))

    def test_invalid_inputs(self):
        for change in [dict(step=0), dict(step=1.5), dict(type="PAYMENT"),
                       dict(amount=np.inf), dict(oldbalanceOrg=-1), dict(oldbalanceDest=np.nan)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_features(self.rows.assign(**change))
