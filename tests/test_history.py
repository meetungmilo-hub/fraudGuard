import os
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4

import psycopg
from psycopg import sql
from fastapi.testclient import TestClient

from src.api import create_app, MODEL_PATH
from src.history import History

URL = os.getenv("FRAUDGUARD_TEST_URL")
ROW = dict(step=700, type="TRANSFER", amount=50000, oldbalanceOrg=50000, oldbalanceDest=0)
DDL = (Path(__file__).resolve().parents[1] / "sql/001_predictions.sql").read_text(encoding="utf8")


class ModeTests(unittest.TestCase):
    def test_disabled(self):
        response = TestClient(create_app()).get("/v1/predictions")
        self.assertEqual(response.status_code, 503)

    def test_unavailable(self):
        with patch.object(History, "connect", side_effect=psycopg.OperationalError("sensitive")):
            client = TestClient(create_app(database_url="unused"))
            response = client.get("/v1/predictions")
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("sensitive", response.text)


@unittest.skipUnless(URL, "Set FRAUDGUARD_TEST_URL for PostgreSQL tests")
class PostgresTests(unittest.TestCase):
    def setUp(self):
        schema = "test_" + uuid4().hex
        with psycopg.connect(URL) as conn:
            conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        self.addCleanup(self.remove_schema, schema)
        self.url = psycopg.conninfo.make_conninfo(URL, options=f"-csearch_path={schema}")
        self.history = History(self.url)
        with self.history.connect() as conn:
            conn.execute(DDL)
            conn.execute(DDL)

    def remove_schema(self, schema):
        with psycopg.connect(URL) as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))

    def test_rollback_and_constraint(self):
        with self.assertRaises(psycopg.errors.CheckViolation), self.history.connect() as conn:
            for score in (.8, 2.0):
                conn.execute("""INSERT INTO predictions
                    (step, transaction_type, amount, score, threshold, model, version)
                    VALUES (1, 'CASH_OUT', 1, %s, .8, 'fixture', 'v1')""", (score,))
        self.assertEqual(self.history.page(10), [])

    @unittest.skipUnless(MODEL_PATH.exists(), "Run Phase 4 first")
    def test_commit_restart_filters_and_errors(self):
        with TestClient(create_app(database_url=self.url)) as client:
            self.assertEqual(client.get("/health").json()["history"], "enabled")
            self.assertEqual(client.post("/v1/predict", json={}).status_code, 422)
            self.assertEqual(self.history.page(10), [])
            ids = []
            for balance in [50000, 1000000, 50000]:
                response = client.post("/v1/predict", json=dict(ROW, oldbalanceOrg=balance))
                self.assertEqual(response.status_code, 200, response.text)
                ids.append(response.json()["prediction_id"])
            with patch.object(History, "add", side_effect=psycopg.OperationalError()):
                self.assertEqual(client.post("/v1/predict", json=ROW).status_code, 503)
        with TestClient(create_app(database_url=self.url)) as client:
            base = "/v1/predictions"
            first = client.get(base + "?limit=2").json()
            self.assertEqual([r["id"] for r in first], ids[::-1][:2])
            self.assertEqual(client.get(base + f"?before_id={ids[1]}").json()[0]["id"], ids[0])
            self.assertEqual([r["id"] for r in client.get(base + "?alert=false").json()], [ids[1]])
            item = client.get(base + f"/{ids[2]}").json()
            self.assertEqual(item["alert"], item["score"] >= item["threshold"])
            self.assertNotIn("oldbalanceOrg", item)
            self.assertEqual(client.get(base + "/999999").status_code, 404)
            self.assertEqual(client.get(base + "?limit=101").status_code, 422)
