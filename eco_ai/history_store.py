import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data" / "personal_ai_users.db"

MAX_HISTORY_LIMIT = 500


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def get_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def validate_user_id(user_id):
    if (
        not isinstance(user_id, int)
        or isinstance(user_id, bool)
        or user_id <= 0
    ):
        raise ValueError("A valid authenticated user ID is required.")


def init_db():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS eco_ai_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                captured_at TEXT NOT NULL,
                snapshot_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_eco_ai_history_user_captured
            ON eco_ai_history(user_id, captured_at DESC)
        """)


def save_snapshot(user_id, snapshot):
    """Save one snapshot for its authenticated owner."""

    validate_user_id(user_id)

    if not isinstance(snapshot, dict):
        raise ValueError("Snapshot must be a dictionary.")

    captured_at = snapshot.get("timestamp_utc")

    if not isinstance(captured_at, str) or not captured_at.strip():
        raise ValueError("Snapshot must contain a valid timestamp_utc.")

    try:
        serialized = json.dumps(
            snapshot,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Snapshot contains invalid JSON data.") from exc

    now = utc_now()

    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO eco_ai_history (
                user_id, captured_at, snapshot_json, created_at
            )
            VALUES (?, ?, ?, ?)
        """, (user_id, captured_at, serialized, now))

        return cursor.lastrowid


def list_snapshots(user_id, limit=100):
    """Return snapshots belonging only to the requested user."""

    validate_user_id(user_id)

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= MAX_HISTORY_LIMIT
    ):
        raise ValueError(
            f"Limit must be between 1 and {MAX_HISTORY_LIMIT}."
        )

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT id, captured_at, snapshot_json, created_at
            FROM eco_ai_history
            WHERE user_id = ?
            ORDER BY captured_at DESC, id DESC
            LIMIT ?
        """, (user_id, limit)).fetchall()

    results = []

    for row in rows:
        try:
            snapshot = json.loads(row["snapshot_json"])
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Stored Eco-AI snapshot is invalid.") from exc

        results.append({
            "id": row["id"],
            "captured_at": row["captured_at"],
            "created_at": row["created_at"],
            "snapshot": snapshot,
        })

    return results
