"""Every prediction is written to SQLite, so the API keeps a record you can query.

SQLite is a single file and ships with Python, which is why it is here: the
point is to see the whole path from an HTTP request to a row in a database.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT    NOT NULL,   -- UTC ISO-8601
    filename      TEXT,
    predicted     TEXT    NOT NULL,   -- class name
    confidence    REAL    NOT NULL,   -- 0..1
    top3          TEXT    NOT NULL,   -- JSON: [{"label": ..., "probability": ...}, ...]
    latency_ms    REAL    NOT NULL,   -- model time for this request
    model_version TEXT    NOT NULL
);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection


def init_db(db_path: str | Path) -> None:
    with connect(db_path) as connection:
        connection.executescript(SCHEMA)


def log_prediction(
    db_path: str | Path,
    *,
    filename: str,
    predicted: str,
    confidence: float,
    top3: Sequence[dict],
    latency_ms: float,
    model_version: str,
) -> int:
    """Insert one row and return its id."""
    with connect(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO predictions (created_at, filename, predicted, confidence, top3, latency_ms, model_version)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                filename,
                predicted,
                float(confidence),
                json.dumps(list(top3)),
                float(latency_ms),
                model_version,
            ),
        )
        return int(cursor.lastrowid)


def recent_predictions(db_path: str | Path, limit: int = 20) -> List[dict]:
    with connect(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


def count_predictions(db_path: str | Path, label: Optional[str] = None) -> int:
    """Handy for the README demo: how many times each class was requested."""
    with connect(db_path) as connection:
        if label:
            row = connection.execute("SELECT COUNT(*) AS n FROM predictions WHERE predicted = ?", (label,)).fetchone()
        else:
            row = connection.execute("SELECT COUNT(*) AS n FROM predictions").fetchone()
    return int(row["n"])
