import os
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from redis import RedisError

from src.api import cached_record, create_app
from src.history import History

ROW = dict(id=12, step=1, transaction_type="TRANSFER", amount=25, score=.9,
           threshold=.8, alert=True, model="demo", version="v1",
           created_at="2026-01-01T00:00:00Z")


class CacheTests(TestCase):
    def setUp(self):
        self.history, self.cache = Mock(), Mock()
        self.history.get.return_value = ROW
        self.cache.get.return_value = None

    def test_miss_hit_and_expiry_setting(self):
        self.assertEqual(cached_record(self.history, self.cache, 12), (ROW, "MISS"))
        self.assertEqual(self.cache.set.call_args.kwargs, {"ex": 60})
        key, data = self.cache.set.call_args.args
        self.assertEqual(key, "fraudguard:v1:prediction:12")
        self.cache.get.return_value = data.encode()
        record, status = cached_record(self.history, self.cache, 12)
        self.assertEqual((record.score, status), (.9, "HIT"))
        self.history.get.assert_called_once_with(12)

    def test_invalid_entry_or_wrong_id(self):
        from src.api import Record
        for value in [b"bad", Record(**dict(ROW, id=2)).model_dump_json()]:
            self.cache.get.return_value = value
            self.assertEqual(cached_record(self.history, self.cache, 12), (ROW, "MISS"))

    def test_missing_row_and_disabled(self):
        self.history.get.return_value = None
        self.assertEqual(cached_record(self.history, self.cache, 12), (None, "MISS"))
        self.cache.set.assert_not_called()
        self.assertEqual(cached_record(self.history, None, 12), (None, "BYPASS"))

    def test_redis_read_and_write_failure(self):
        self.cache.set.side_effect = RedisError()
        self.assertEqual(cached_record(self.history, self.cache, 12), (ROW, "BYPASS"))
        self.cache.get.side_effect = RedisError()
        self.assertEqual(cached_record(self.history, self.cache, 12), (ROW, "BYPASS"))

    def test_pool_bounds(self):
        for size in [-1, 33]:
            with self.assertRaises(ValueError):
                create_app(pool_size=size)


@skipUnless(os.getenv("FRAUDGUARD_TEST_URL"), "Requires PostgreSQL")
class PoolTests(TestCase):
    def test_reuse_after_rollback_and_shutdown(self):
        history = History(os.environ["FRAUDGUARD_TEST_URL"])
        with history.pooled(1):
            with self.assertRaises(ValueError), history.connect() as conn:
                pid = conn.info.backend_pid
                conn.execute("CREATE TEMP TABLE rollback_test (id integer)")
                raise ValueError("rollback")
            with history.connect() as conn:
                self.assertEqual(conn.info.backend_pid, pid)
                self.assertIsNone(conn.execute("SELECT to_regclass('pg_temp.rollback_test') AS t").fetchone()["t"])
            pool = history.pool
        self.assertTrue(pool.closed)
        self.assertIsNone(history.pool)
