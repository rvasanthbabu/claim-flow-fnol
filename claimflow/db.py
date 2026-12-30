"""SQLite stand-in for the insurer's policy-admin and claims systems."""
import json
import sqlite3
from contextlib import contextmanager

from claimflow import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS policies (
  policy_id TEXT PRIMARY KEY, holder_name TEXT, email TEXT, product TEXT, status TEXT,
  coverage_types TEXT, deductible REAL, coverage_limit REAL, start_date TEXT, end_date TEXT);
CREATE TABLE IF NOT EXISTS claims (
  claim_id TEXT PRIMARY KEY, policy_id TEXT, loss_type TEXT, loss_date TEXT, location TEXT,
  description TEXT, injury INTEGER, severity INTEGER, est_cost REAL, confidence REAL,
  photo_ref TEXT, queue TEXT, status TEXT, flags TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS notifications (
  id INTEGER PRIMARY KEY AUTOINCREMENT, claim_id TEXT, to_email TEXT, subject TEXT,
  body TEXT, mode TEXT, sent_at TEXT);
CREATE TABLE IF NOT EXISTS escalations (
  ticket_id TEXT PRIMARY KEY, claim_id TEXT, policy_id TEXT, reason TEXT, created_at TEXT);
"""


def connect():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def session():
    conn = connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(reset=False):
    """Create tables and load data/policies.json (run generate_data.py first)."""
    if reset and config.DB_PATH.exists():
        config.DB_PATH.unlink()
    with session() as conn:
        conn.executescript(SCHEMA)
        if conn.execute("SELECT COUNT(*) FROM policies").fetchone()[0] == 0:
            seed = config.DATA_DIR / "policies.json"
            if not seed.exists():
                raise FileNotFoundError("data/policies.json missing. Run: python -m claimflow.generate_data")
            for p in json.loads(seed.read_text()):
                conn.execute(
                    "INSERT INTO policies VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (p["policy_id"], p["holder_name"], p["email"], p["product"], p["status"],
                     ",".join(p["coverage_types"]), p["deductible"], p["coverage_limit"],
                     p["start_date"], p["end_date"]),
                )
