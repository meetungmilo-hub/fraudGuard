import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

from src.features import INPUTS
from src.selection import (cost_curve, fit_decision, load_holdout, validation_windows,
                           winner)
from src.training import candidates


class SelectionTests(unittest.TestCase):
    def test_boundaries_and_holdout(self):
        df = pd.DataFrame([(step, "TRANSFER", 1, 2, 3, 0)
                           for step in [521, 555, 556, 593, 594, 631, 632]]
                          + [(633, "PAYMENT", 1, 2, 3, 1)], columns=[*INPUTS, "isFraud"])
        windows = validation_windows(df.iloc[:6])
        self.assertEqual([list(x.step) for x in windows], [[521, 555], [556, 593], [594, 631]])
        with self.assertRaises(ValueError):
            validation_windows(df)
        with tempfile.TemporaryDirectory() as folder:
            path = folder + "/data.csv"
            df.to_csv(path, index=False)
            self.assertEqual(list(load_holdout(path).step), [632])

    def test_sweep_including_ties_and_endpoints(self):
        y = np.array([0, 1, 0, 1, 0])
        scores = np.array([1., .8, .8, .2, 0.])
        curve = cost_curve(y, scores)
        self.assertEqual(len(curve), 5)
        for row in curve.itertuples():
            flags = scores >= row.threshold
            self.assertEqual(row.cost, sum(flags & (y == 0)) + 10*sum(~flags & (y == 1)))
        self.assertEqual(curve.iloc[0].fp, 0)
        self.assertEqual(curve.iloc[-1].fp, 3)
        with self.assertRaises(ValueError):
            cost_curve([1], [np.nan])

    def test_cost_changes_decision(self):
        cheap = cost_curve([0, 1], [.7, .4], 1)
        expensive = cost_curve([0, 1], [.7, .4], 10)
        self.assertGreater(cheap.loc[cheap.cost.idxmin(), "threshold"], 1)
        self.assertEqual(expensive.loc[expensive.cost.idxmin(), "threshold"], .4)
        self.assertEqual(winner({"A": dict(cost=1, logloss=.5),
                                 "B": dict(cost=1, logloss=.4)}), "B")

    def test_calibration_independent_of_selection_labels_and_roundtrip(self):
        def rows(step):
            return pd.DataFrame([(step, "TRANSFER", 4, 4, 0, 1),
                                 (step, "CASH_OUT", 1, 4, 2, 0)]*12,
                                columns=[*INPUTS, "isFraud"])
        cal, select = rows(556), rows(594)
        with tempfile.TemporaryDirectory() as folder:
            for name, pipe in candidates(rows(1), rows(521)):
                d, report, *_ = fit_decision(name, pipe, cal, select)
                other, *_ = fit_decision(name, pipe, cal, select.assign(isFraud=1-select.isFraud))
                np.testing.assert_allclose(d.score(select), other.score(select))
                self.assertLessEqual(report["cost"], report["cost_at_half"])
                joblib.dump(d, folder + "/test.joblib")
                loaded = joblib.load(folder + "/test.joblib")
                one = select[list(INPUTS)].iloc[[0]]
                np.testing.assert_array_equal(loaded.predict(one), d.predict(select)[:1])
