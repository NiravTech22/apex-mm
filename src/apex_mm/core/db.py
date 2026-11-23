"""SQLite persistence with explicit transactions and foreign-key enforcement."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
 id TEXT PRIMARY KEY, kind TEXT NOT NULL, created_at TEXT NOT NULL,
 git_commit TEXT NOT NULL, config TEXT NOT NULL, seeds TEXT NOT NULL,
 snapshots TEXT NOT NULL, status TEXT NOT NULL, metrics TEXT, artifacts TEXT NOT NULL,
 error TEXT
);
CREATE TABLE IF NOT EXISTS holdings_snapshots (
 id TEXT PRIMARY KEY, as_of TEXT NOT NULL, base_currency TEXT NOT NULL,
 source_sha256 TEXT NOT NULL, holdings TEXT NOT NULL
);
"""


@contextmanager
def connect(path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(SCHEMA)
    try:
        with connection:
            yield connection
    finally:
        connection.close()
