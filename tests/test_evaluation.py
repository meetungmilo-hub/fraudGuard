import unittest

from src.evaluation import evaluate


class EvaluationTests(unittest.TestCase):
    def test_rule(self):
        m = evaluate([1, 1, 0, 0, 0], [3, 1, 8, 2, 3], flags=[1, 0, 1, 0, 0])
        self.assertEqual([m[k] for k in ("tn", "fp", "fn", "tp")], [2, 1, 1, 1])
        self.assertEqual([m[k] for k in ("precision", "recall", "f1")], [.5]*3)
        self.assertEqual(m["fpr"], 1/3)
        self.assertEqual(m["amount_recall"], .75)
        self.assertNotIn("ap", m)
        self.assertNotIn("roc_auc", m)

    def test_scores(self):
        m = evaluate([1, 0, 1, 0], [1]*4, scores=[.9, .8, .5, .1])
        self.assertAlmostEqual(m["ap"], (1 + 2/3)/2)
        self.assertEqual(m["roc_auc"], .75)
        self.assertEqual(m["recall"], 1)
