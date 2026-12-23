import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
from fastapi.testclient import TestClient

from src.api import MODEL_PATH, create_app
from src.features import INPUTS

ROW = dict(step=700, type="TRANSFER", amount=50000, oldbalanceOrg=50000, oldbalanceDest=0)


class StubDecision:
    name = "fixture"
    threshold = 0.8

    def score(self, rows):
        assert tuple(rows.columns) == INPUTS
        return [0.8 if rows.type.iloc[0] == "TRANSFER" else 0.79]


class ApiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fixture.joblib"
        self.artifact = dict(version="phase4-v1", inputs=INPUTS, decision=StubDecision())
        joblib.dump(self.artifact, self.path)

    def test_startup_and_inclusive_threshold(self):
        with patch("src.api.joblib.load", wraps=joblib.load) as load:
            with TestClient(create_app(self.path)) as client:
                self.assertEqual(client.get("/health").json()["status"], "ready")
                self.assertIn("/v1/predict", client.get("/openapi.json").json()["paths"])
                result = client.post("/v1/predict", json=ROW)
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json(), dict(score=.8, threshold=.8, alert=True,
                                                     model="fixture", version="phase4-v1"))
                other = dict(ROW, type="CASH_OUT", oldbalanceOrg=None, oldbalanceDest=None)
                self.assertFalse(client.post("/v1/predict", json=other).json()["alert"])
            load.assert_called_once_with(self.path)

    def test_reject_bad_fields_before_inference(self):
        with TestClient(create_app(self.path)) as client:
            for change in [dict(step=0), dict(step=True), dict(type="PAYMENT"),
                           dict(amount=-1), dict(amount="10"), dict(oldbalanceDest=-2),
                           dict(amount=None), dict(isFraud=1), dict(newbalanceOrig=2)]:
                with self.subTest(change=change):
                    self.assertEqual(client.post("/v1/predict", json=dict(ROW, **change)).status_code, 422)
            self.assertEqual(client.post("/v1/predict", json={}).status_code, 422)
            invalid = client.post("/v1/predict", content='{"amount":NaN}',
                                  headers={"Content-Type": "application/json"})
            self.assertEqual(invalid.status_code, 422)
            self.assertNotIn("input", invalid.json()["detail"][0])

    def test_fail_startup_without_compatible_artifact(self):
        joblib.dump(dict(self.artifact, inputs=INPUTS[::-1]), self.path)
        for path in [self.path, self.path.with_name("missing.joblib")]:
            with self.assertRaises(RuntimeError), TestClient(create_app(path)):
                self.fail("unexpected startup")

    @unittest.skipUnless(MODEL_PATH.is_file(), "Run Phase 4 for integration test")
    def test_matches_local_artifact(self):
        decision = joblib.load(MODEL_PATH)["decision"]
        with TestClient(create_app()) as client:
            for data in [ROW, dict(ROW, oldbalanceOrg=1000000),
                         dict(ROW, type="CASH_OUT", oldbalanceOrg=None, oldbalanceDest=None)]:
                frame = pd.DataFrame([data])
                output = client.post("/v1/predict", json=data).json()
                self.assertAlmostEqual(output["score"], decision.score(frame)[0])
                self.assertEqual(output["alert"], bool(decision.predict(frame)[0]))
