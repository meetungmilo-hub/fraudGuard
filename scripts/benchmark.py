"""Bounded local HTTP comparison. Run against the Phase 8 Compose demo only."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from http.client import HTTPConnection
import json
from math import ceil
import os
from pathlib import Path
import subprocess
from threading import Barrier
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
WORKERS, COUNT, WARM = 4, 120, 8
ROW = json.dumps(dict(step=700, type="TRANSFER", amount=50000,
                      oldbalanceOrg=50000, oldbalanceDest=0))


def request(conn, item):
    path = "/v1/predict" if item is None else f"/v1/predictions/{item}"
    start = perf_counter()
    conn.request("POST" if item is None else "GET", path,
                 ROW if item is None else None, {"Content-Type": "application/json"})
    response = conn.getresponse()
    result = json.load(response)
    ms = (perf_counter() - start) * 1000
    if response.status != 200 or not result.get("alert") or result.get("version") != "phase4-v1":
        raise RuntimeError(f"Unexpected response on {path}: {response.status}")
    if item is not None and result["id"] != item:
        raise RuntimeError("Incorrect cached ID")
    return ms, result.get("prediction_id", item), response.getheader("X-Cache")


def measure(items):
    """One persistent HTTP connection per worker. Exclude warm-up requests."""
    ready = Barrier(WORKERS, timeout=30)

    def worker(index):
        client = HTTPConnection("127.0.0.1", 8018, timeout=10)
        try:
            batch = items[index::WORKERS]
            for item in batch[:WARM // WORKERS]:
                request(client, item)
            ready.wait()
            start = perf_counter()
            rows = [request(client, item) for item in batch[WARM // WORKERS:]]
            return start, perf_counter(), rows
        finally:
            client.close()

    with ThreadPoolExecutor(WORKERS) as executor:
        batches = list(executor.map(worker, range(WORKERS)))
    elapsed = max(b[1] for b in batches) - min(b[0] for b in batches)
    rows = [row for _, _, batch in batches for row in batch]
    times = sorted(row[0] for row in rows)
    summary = {f"p{p}_ms": round(times[ceil(p * COUNT / 100) - 1], 3) for p in (50, 95, 99)}
    summary.update(requests=COUNT, rps=round(COUNT / elapsed, 2),
                   cache=dict(Counter(status for _, _, status in rows if status)))
    return summary, [row[1] for row in rows]


def configure(env_file, size, use_cache):
    env = dict(os.environ, FG8_POOL_SIZE=str(size),
               FG8_REDIS_URL="redis://cache:6379/0" if use_cache else "")
    subprocess.run(["docker", "compose", "--env-file", env_file, "-f", "compose.yaml",
                    "-f", "compose.performance.yaml", "-p", "fraudguard-phase8",
                    "up", "-d", "--no-build", "--wait", "--wait-timeout", "90"],
                   env=env, cwd=ROOT, check=True)


def run(env_file):
    report = {}
    try:
        for mode, size, enabled in [("direct", 0, False), ("pool", 4, False), ("redis", 4, True)]:
            configure(env_file, size, enabled)
            post, ids = measure([None] * (COUNT + WARM))
            if len(set(ids)) != COUNT:
                raise RuntimeError("Expected distinct POST ids")
            # Prime the HTTP clients on one ID reserved for repeated reads.
            # Add one extra row so every measured cold request uses a fresh ID.
            client = HTTPConnection("127.0.0.1", 8018, timeout=10)
            try:
                _, hot_id, _ = request(client, None)
            finally:
                client.close()
            distinct, _ = measure([hot_id] * WARM + ids)
            hot, _ = measure([hot_id] * (COUNT + WARM))
            if distinct["cache"] != {"MISS" if enabled else "BYPASS": COUNT} or (
                    hot["cache"] != {"HIT" if enabled else "BYPASS": COUNT}):
                raise RuntimeError("Unexpected cache behavior, check Redis and environment")
            report[mode] = dict(post=post, distinct=distinct, hot=hot)
            print(mode, report[mode], flush=True)
    finally:
        configure(env_file, 4, True)
    return report


def export_csv(path, reports):
    with path.open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow("run mode workload requests p50_ms p95_ms p99_ms rps hits misses bypass".split())
        for i, report in enumerate(reports, 1):
            for mode, workloads in report.items():
                for name, row in workloads.items():
                    writer.writerow([i, mode, name, row["requests"], row["p50_ms"], row["p95_ms"],
                                     row["p99_ms"], row["rps"],
                                     *[row["cache"].get(k, 0) for k in ("HIT", "MISS", "BYPASS")]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("env_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    export_csv(args.output, [run(args.env_file.resolve()) for _ in range(args.rounds)])
