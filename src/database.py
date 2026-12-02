"""SQLite persistence for session summaries and explicit still-capture metadata."""

from __future__ import annotations

import csv
import io
import json
import math
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.utils import project_path

SESSION_COLUMNS = (
    "session_id",
    "start_time",
    "end_time",
    "duration",
    "total_unique_tracks",
    "average_confidence",
    "latitude",
    "longitude",
)


def _connect(database_path: str | Path | None = None) -> sqlite3.Connection:
    path = project_path(database_path or "database/street_litter.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def _connection(database_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    connection = _connect(database_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(database_path: str | Path | None = None) -> None:
    with _connection(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS detection_sessions (
                session_id TEXT PRIMARY KEY,
                start_time TEXT NOT NULL,
                end_time TEXT NOT NULL,
                duration REAL NOT NULL CHECK (duration >= 0),
                total_unique_tracks INTEGER NOT NULL CHECK (total_unique_tracks >= 0),
                average_confidence REAL NOT NULL CHECK (average_confidence >= 0 AND average_confidence <= 1),
                latitude REAL,
                longitude REAL,
                CHECK ((latitude IS NULL AND longitude IS NULL) OR
                       (latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180))
            );
            CREATE TABLE IF NOT EXISTS category_statistics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES detection_sessions(session_id) ON DELETE CASCADE,
                category_name TEXT NOT NULL,
                object_count INTEGER NOT NULL CHECK (object_count >= 0),
                UNIQUE(session_id, category_name)
            );
            CREATE INDEX IF NOT EXISTS idx_sessions_start_time ON detection_sessions(start_time);
            CREATE INDEX IF NOT EXISTS idx_category_name ON category_statistics(category_name);
            CREATE TABLE IF NOT EXISTS frame_captures (
                capture_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                captured_at TEXT NOT NULL,
                image_path TEXT NOT NULL,
                category_counts_json TEXT NOT NULL,
                total_detections INTEGER NOT NULL CHECK (total_detections >= 0),
                average_confidence REAL NOT NULL CHECK (average_confidence >= 0 AND average_confidence <= 1),
                inference_ms REAL NOT NULL CHECK (inference_ms >= 0),
                latitude REAL,
                longitude REAL,
                CHECK ((latitude IS NULL AND longitude IS NULL) OR
                       (latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180))
            );
            CREATE INDEX IF NOT EXISTS idx_captures_captured_at ON frame_captures(captured_at);
            """
        )


def save_session(
    summary: dict[str, Any],
    category_counts: dict[str, int],
    latitude: float | None = None,
    longitude: float | None = None,
    database_path: str | Path | None = None,
) -> str:
    if (latitude is None) != (longitude is None):
        raise ValueError("Provide both latitude and longitude, or leave both blank.")
    if latitude is not None and (
        not math.isfinite(float(latitude))
        or not math.isfinite(float(longitude))
        or not (-90 <= latitude <= 90 and -180 <= longitude <= 180)
    ):
        raise ValueError("Coordinates are out of range.")
    start = str(summary.get("start_time") or datetime.now(timezone.utc).isoformat())
    end = str(summary.get("end_time") or datetime.now(timezone.utc).isoformat())
    duration = float(summary.get("duration", 0.0))
    if not math.isfinite(duration):
        raise ValueError("Duration must be finite.")
    duration = max(0.0, duration)
    total = max(0, int(summary.get("total_unique_tracks", 0)))
    average = float(summary.get("average_confidence", 0.0))
    if not math.isfinite(average):
        raise ValueError("Average confidence must be finite.")
    average = min(1.0, max(0.0, average))
    session_id = str(summary.get("session_id") or uuid.uuid4())
    counts = {str(key): max(0, int(value)) for key, value in category_counts.items()}
    initialize_database(database_path)
    with _connection(database_path) as connection:
        connection.execute(
            """INSERT INTO detection_sessions
               (session_id, start_time, end_time, duration, total_unique_tracks,
                average_confidence, latitude, longitude)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (session_id, start, end, duration, total, average, latitude, longitude),
        )
        connection.executemany(
            """INSERT INTO category_statistics (session_id, category_name, object_count)
               VALUES (?, ?, ?)""",
            [(session_id, name, count) for name, count in counts.items()],
        )
    return session_id


def save_capture_record(
    session_id: str,
    captured_at: str,
    image_path: str,
    category_counts: dict[str, int],
    average_confidence: float,
    inference_ms: float,
    latitude: float | None = None,
    longitude: float | None = None,
    database_path: str | Path | None = None,
    capture_id: str | None = None,
) -> str:
    """Persist metadata for a still frame that the operator explicitly saved."""
    if not session_id.strip() or not captured_at.strip() or not image_path.strip():
        raise ValueError("Session, capture time, and image path are required.")
    if (latitude is None) != (longitude is None):
        raise ValueError("Provide both coordinates, or leave both blank.")
    if latitude is not None and (
        not math.isfinite(float(latitude))
        or not math.isfinite(float(longitude))
        or not (-90 <= latitude <= 90 and -180 <= longitude <= 180)
    ):
        raise ValueError("Coordinates are out of range.")
    confidence = float(average_confidence)
    inference = float(inference_ms)
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("Average confidence must be between 0 and 1.")
    if not math.isfinite(inference) or inference < 0.0:
        raise ValueError("Inference time must be finite and nonnegative.")
    counts = {str(name): int(count) for name, count in category_counts.items()}
    if any(count < 0 for count in counts.values()):
        raise ValueError("Detection counts cannot be negative.")
    total = sum(counts.values())
    saved_id = str(capture_id or uuid.uuid4())
    initialize_database(database_path)
    with _connection(database_path) as connection:
        connection.execute(
            """INSERT INTO frame_captures
               (capture_id, session_id, captured_at, image_path, category_counts_json,
                total_detections, average_confidence, inference_ms, latitude, longitude)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                saved_id,
                session_id,
                captured_at,
                image_path,
                json.dumps(counts, sort_keys=True),
                total,
                confidence,
                inference,
                latitude,
                longitude,
            ),
        )
    return saved_id


def fetch_captures(database_path: str | Path | None = None) -> list[dict[str, Any]]:
    initialize_database(database_path)
    with _connection(database_path) as connection:
        rows = connection.execute(
            "SELECT * FROM frame_captures ORDER BY captured_at DESC"
        ).fetchall()
    records: list[dict[str, Any]] = []
    for row in rows:
        record = dict(row)
        raw_counts = record.pop("category_counts_json")
        try:
            record["category_counts"] = {
                str(name): int(count) for name, count in json.loads(raw_counts).items()
            }
        except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
            record["category_counts"] = {}
        records.append(record)
    return records


def delete_capture_record(
    capture_id: str, database_path: str | Path | None = None
) -> bool:
    initialize_database(database_path)
    with _connection(database_path) as connection:
        cursor = connection.execute(
            "DELETE FROM frame_captures WHERE capture_id = ?", (capture_id,)
        )
        return cursor.rowcount > 0


def fetch_sessions(
    search: str = "",
    start_date: str | None = None,
    end_date: str | None = None,
    database_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    initialize_database(database_path)
    sql = """SELECT s.*, COALESCE(SUM(c.object_count), 0) AS category_total
             FROM detection_sessions s LEFT JOIN category_statistics c
             ON c.session_id = s.session_id WHERE 1=1"""
    params: list[Any] = []
    if search.strip():
        sql += " AND (s.session_id LIKE ? OR CAST(s.latitude AS TEXT) LIKE ? OR CAST(s.longitude AS TEXT) LIKE ?)"
        term = f"%{search.strip()}%"
        params.extend([term, term, term])
    if start_date:
        sql += " AND substr(s.start_time, 1, 10) >= ?"
        params.append(start_date)
    if end_date:
        sql += " AND substr(s.start_time, 1, 10) <= ?"
        params.append(end_date)
    sql += " GROUP BY s.session_id ORDER BY s.start_time DESC"
    with _connection(database_path) as connection:
        return [dict(row) for row in connection.execute(sql, params).fetchall()]


def fetch_category_counts(
    session_id: str | None = None, database_path: str | Path | None = None
) -> dict[str, int]:
    initialize_database(database_path)
    sql = "SELECT category_name, SUM(object_count) AS total FROM category_statistics"
    params: tuple[Any, ...] = ()
    if session_id:
        sql += " WHERE session_id = ?"
        params = (session_id,)
    sql += " GROUP BY category_name ORDER BY category_name"
    with _connection(database_path) as connection:
        return {str(row["category_name"]): int(row["total"] or 0) for row in connection.execute(sql, params)}


def fetch_categories_for_sessions(database_path: str | Path | None = None) -> dict[str, dict[str, int]]:
    initialize_database(database_path)
    with _connection(database_path) as connection:
        rows = connection.execute(
            "SELECT session_id, category_name, object_count FROM category_statistics"
        ).fetchall()
    result: dict[str, dict[str, int]] = {}
    for row in rows:
        result.setdefault(str(row["session_id"]), {})[str(row["category_name"])] = int(row["object_count"])
    return result


def delete_session(session_id: str, database_path: str | Path | None = None) -> bool:
    initialize_database(database_path)
    with _connection(database_path) as connection:
        cursor = connection.execute("DELETE FROM detection_sessions WHERE session_id = ?", (session_id,))
        return cursor.rowcount > 0


def export_sessions_csv(database_path: str | Path | None = None) -> str:
    sessions = fetch_sessions(database_path=database_path)
    categories = fetch_categories_for_sessions(database_path)
    output = io.StringIO(newline="")
    category_names = sorted({name for values in categories.values() for name in values})
    writer = csv.DictWriter(output, fieldnames=list(SESSION_COLUMNS) + category_names)
    writer.writeheader()
    for session in sessions:
        row = {key: session.get(key) for key in SESSION_COLUMNS}
        row.update(categories.get(str(session["session_id"]), {}))
        writer.writerow(row)
    return output.getvalue()

