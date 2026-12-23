"""Short, parameterized PostgreSQL transactions for prediction history."""
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


class History:
    def __init__(self, url: str):
        self.url = url
        self.pool = None

    @contextmanager
    def pooled(self, size):
        with ConnectionPool(self.url, min_size=1, max_size=size, timeout=3,
                            kwargs={"row_factory": dict_row, "connect_timeout": 3},
                            check=ConnectionPool.check_connection, open=False) as pool:
            self.pool = pool
            try:
                yield
            finally:
                self.pool = None

    def connect(self):
        if self.pool is not None:
            return self.pool.connection()
        return psycopg.connect(self.url, row_factory=dict_row, connect_timeout=3)

    def check(self):
        with self.connect() as conn:
            conn.execute("SELECT id FROM predictions LIMIT 0")

    def add(self, transaction, result):
        with self.connect() as conn:
            row = conn.execute(
                """INSERT INTO predictions
                       (step, transaction_type, amount, score, threshold, model, version)
                   VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                (transaction.step, transaction.type, transaction.amount, result.score,
                 result.threshold, result.model, result.version),
            ).fetchone()
            return row["id"]

    def get(self, prediction_id):
        with self.connect() as conn:
            return conn.execute("SELECT * FROM predictions WHERE id = %s",
                                (prediction_id,)).fetchone()

    def page(self, limit, before_id=None, alert=None):
        conditions, values = [], []
        if before_id is not None:
            conditions.append("id < %s")
            values.append(before_id)
        if alert is not None:
            conditions.append("alert = %s")
            values.append(alert)
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self.connect() as conn:
            return conn.execute("SELECT * FROM predictions" + where + " ORDER BY id DESC LIMIT %s",
                                [*values, limit]).fetchall()
