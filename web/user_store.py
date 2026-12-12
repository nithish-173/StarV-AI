import sqlite3
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data" / "personal_ai_users.db"


@contextmanager
def get_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                provider TEXT NOT NULL,
                provider_subject TEXT NOT NULL,
                email TEXT,
                email_verified INTEGER NOT NULL DEFAULT 0,
                name TEXT,
                username TEXT,
                date_of_birth TEXT,
                created_at TEXT NOT NULL,
                last_login TEXT NOT NULL,
                UNIQUE(provider, provider_subject)
            )
        """)


def upsert_user(provider, subject, email=None,
                email_verified=False, name=None):
    now = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        connection.execute("""
            INSERT INTO users (
                provider, provider_subject, email,
                email_verified, name, created_at, last_login
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(provider, provider_subject)
            DO UPDATE SET
                email = excluded.email,
                email_verified = excluded.email_verified,
                name = COALESCE(excluded.name, users.name),
                last_login = excluded.last_login
        """, (
            provider, subject, email,
            int(bool(email_verified)), name, now, now
        ))

        row = connection.execute("""
            SELECT * FROM users
            WHERE provider = ? AND provider_subject = ?
        """, (provider, subject)).fetchone()

        return dict(row)


def get_user(provider, subject):
    with get_connection() as connection:
        row = connection.execute("""
            SELECT * FROM users
            WHERE provider = ? AND provider_subject = ?
        """, (provider, subject)).fetchone()

        return dict(row) if row else None


def get_user_by_id(user_id):
    if (
        not isinstance(user_id, int)
        or isinstance(user_id, bool)
        or user_id <= 0
    ):
        return None
    with get_connection() as connection:
        row = connection.execute("""
            SELECT * FROM users
            WHERE id = ?
        """, (user_id,)).fetchone()

        return dict(row) if row else None


def update_profile(provider, subject, name, username, date_of_birth):
    with get_connection() as connection:
        cursor = connection.execute("""
            UPDATE users
            SET name = ?, username = ?, date_of_birth = ?
            WHERE provider = ? AND provider_subject = ?
        """, (name, username, date_of_birth, provider, subject))

        if cursor.rowcount == 0:
            return None

        row = connection.execute("""
            SELECT * FROM users
            WHERE provider = ? AND provider_subject = ?
        """, (provider, subject)).fetchone()

        return dict(row) if row else None
