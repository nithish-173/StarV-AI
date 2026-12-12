import sqlite3
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data" / "personal_ai_users.db"


def get_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def init_db():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL DEFAULT 'New conversation',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id)
                    REFERENCES users(id) ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversation_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                position INTEGER NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(conversation_id)
                    ON DELETE CASCADE,
                UNIQUE (conversation_id, position)
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
            ON conversations(user_id, updated_at DESC)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation_position
            ON conversation_messages(conversation_id, position)
        """)


def save_conversation(user_id, conversation_id, title, messages):
    now = utc_now()

    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO conversations (
                conversation_id, user_id, title, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                title = excluded.title,
                updated_at = excluded.updated_at
            WHERE conversations.user_id = excluded.user_id
        """, (conversation_id, user_id, title, now, now))

        if cursor.rowcount != 1:
            return False

        connection.execute("""
            DELETE FROM conversation_messages
            WHERE conversation_id = ?
        """, (conversation_id,))

        connection.executemany("""
            INSERT INTO conversation_messages (
                conversation_id, position, role, content, created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, [
            (conversation_id, index, message["role"],
             message["content"], now)
            for index, message in enumerate(messages)
        ])

    return True


def list_conversations(user_id):
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT conversation_id, title, created_at, updated_at
            FROM conversations
            WHERE user_id = ?
            ORDER BY updated_at DESC
        """, (user_id,)).fetchall()

    return [dict(row) for row in rows]


def get_conversation(user_id, conversation_id):
    with get_connection() as connection:
        conversation = connection.execute("""
            SELECT conversation_id, title, created_at, updated_at
            FROM conversations
            WHERE conversation_id = ? AND user_id = ?
        """, (conversation_id, user_id)).fetchone()

        if not conversation:
            return None

        messages = connection.execute("""
            SELECT role, content, created_at
            FROM conversation_messages
            WHERE conversation_id = ?
            ORDER BY position ASC
        """, (conversation_id,)).fetchall()

    result = dict(conversation)
    result["messages"] = [dict(row) for row in messages]
    return result


def delete_conversation(user_id, conversation_id):
    with get_connection() as connection:
        cursor = connection.execute("""
            DELETE FROM conversations
            WHERE conversation_id = ? AND user_id = ?
        """, (conversation_id, user_id))

        return cursor.rowcount == 1


def database_schema():
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT name, type
            FROM sqlite_master
            WHERE type IN ('table', 'index')
              AND name NOT LIKE 'sqlite_%'
            ORDER BY type, name
        """).fetchall()

    return [dict(row) for row in rows]
