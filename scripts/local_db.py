"""Windows demo cluster. Run from the repository root with PostgreSQL 18 on PATH."""
import os
from pathlib import Path
import secrets
import subprocess
import sys

import psycopg
from psycopg import sql

ROOT = Path(os.environ["LOCALAPPDATA"]) / "FraudGuard"
DATA = ROOT / "pg18"
ADMIN = ROOT / "admin.txt"
URL = ROOT / "database-url.txt"
HOST = "127.0.0.1"
PORT = 55436


def start():
    ROOT.mkdir(exist_ok=True)
    if not (DATA / "PG_VERSION").exists():
        if not ADMIN.exists():
            ADMIN.write_text(secrets.token_hex(32), encoding="ascii")
        subprocess.run(["initdb", "-D", DATA, "-U", "fg_admin", "--encoding=UTF8",
                        "--locale=C", "--auth=scram-sha-256", f"--pwfile={ADMIN}"], check=True)
    if subprocess.run(["pg_ctl", "-D", DATA, "status"], stdout=subprocess.DEVNULL).returncode:
        subprocess.run(["pg_ctl", "-D", DATA, "-l", ROOT / "postgres.log",
                        "-o", f"-h {HOST} -p {PORT}", "-w", "start"], check=True)
    options = dict(host=HOST, port=PORT, user="fg_admin", password=ADMIN.read_text().strip(),
                   connect_timeout=4)
    if not URL.exists():
        URL.write_text(f"postgresql://fg_api:{secrets.token_hex(32)}@{HOST}:{PORT}/fraudguard",
                       encoding="ascii")
    with psycopg.connect(dbname="postgres", autocommit=True, **options) as conn:
        if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname='fg_api'").fetchone():
            password = psycopg.conninfo.conninfo_to_dict(URL.read_text())["password"]
            conn.execute(sql.SQL("CREATE ROLE fg_api LOGIN PASSWORD {}").format(sql.Literal(password)))
        for name in ("fraudguard", "fraudguard_test"):
            if not conn.execute("SELECT 1 FROM pg_database WHERE datname=%s", (name,)).fetchone():
                conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    with psycopg.connect(dbname="fraudguard", **options) as conn:
        conn.execute(Path("sql/001_predictions.sql").read_text(encoding="utf-8"))
        conn.execute("GRANT SELECT, INSERT ON predictions TO fg_api")
    with psycopg.connect(dbname="fraudguard_test", **options) as conn:
        conn.execute("GRANT CREATE ON DATABASE fraudguard_test TO fg_api")
    print("FraudGuard PostgreSQL ready on loopback port", PORT)


if __name__ == "__main__":
    if sys.argv[1:] == ["start"]:
        start()
    elif sys.argv[1:] == ["stop"]:
        subprocess.run(["pg_ctl", "-D", DATA, "-w", "stop"], check=True)
    else:
        raise SystemExit("Usage: python scripts/local_db.py start|stop")
