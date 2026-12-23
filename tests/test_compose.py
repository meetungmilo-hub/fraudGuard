"""Opt-in live HTTP test. Each run adds two synthetic records to the demo volume."""
from http.client import HTTPConnection
import json
import os
import unittest


def request(path, payload=None):
    port = 8018 if os.getenv("FRAUDGUARD_COMPOSE_TEST") == "8" else 8017
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        body = None if payload is None else json.dumps(payload)
        conn.request("GET" if payload is None else "POST", path, body,
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, json.load(response)
    finally:
        conn.close()


@unittest.skipUnless(os.getenv("FRAUDGUARD_COMPOSE_TEST") in ("1", "8"), "Requires local Compose stack")
class ComposeTests(unittest.TestCase):
    def test_live_prediction_and_storage(self):
        status, health = request("/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["history"], "enabled")
        self.assertEqual(request("/v1/predict", {})[0], 422)
        for balance, expected in [(50000, True), (1000000, False)]:
            status, result = request("/v1/predict", dict(
                step=700, type="TRANSFER", amount=50000, oldbalanceOrg=balance, oldbalanceDest=0))
            self.assertEqual(status, 200)
            self.assertEqual(result["alert"], expected)
            status, saved = request(f"/v1/predictions/{result['prediction_id']}")
            self.assertEqual(status, 200)
            for key in ("model", "score", "threshold", "alert", "version"):
                self.assertEqual(result[key], saved[key])
