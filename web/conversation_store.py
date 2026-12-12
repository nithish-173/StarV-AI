import sqlite3
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data" / "personal_ai_users.db"

AGENT_IDS = frozenset({
    "main_chat",
    "coding_agent",
    "research_agent",
    "memory_agent",
    "browser_agent",
    "task_agent",
    "system_agent",
})


def validate_agent_id(agent_id):
    if agent_id not in AGENT_IDS:
        raise ValueError(f"Unsupported agent_id: {agent_id!r}")
    return agent_id


@contextmanager
def get_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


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
                agent_id TEXT NOT NULL DEFAULT 'main_chat',
                FOREIGN KEY (user_id)
                    REFERENCES users(id) ON DELETE CASCADE
            )
        """)

        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(conversations)"
            )
        }

        if "agent_id" not in columns:
            connection.execute("""
                ALTER TABLE conversations
                ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'main_chat'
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
            CREATE INDEX IF NOT EXISTS idx_conversations_user_agent_updated
            ON conversations(user_id, agent_id, updated_at DESC)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation_position
            ON conversation_messages(conversation_id, position)
        """)


def save_conversation(
    user_id, conversation_id, title, messages, agent_id="main_chat"
):
    agent_id = validate_agent_id(agent_id)
    now = utc_now()

    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO conversations (
                conversation_id, user_id, title,
                created_at, updated_at, agent_id
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                title = excluded.title,
                updated_at = excluded.updated_at
            WHERE conversations.user_id = excluded.user_id
              AND conversations.agent_id = excluded.agent_id
        """, (
            conversation_id, user_id, title,
            now, now, agent_id
        ))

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
            (
                conversation_id,
                index,
                message["role"],
                message["content"],
                now,
            )
            for index, message in enumerate(messages)
        ])

    return True


def list_conversations(user_id, agent_id="main_chat"):
    agent_id = validate_agent_id(agent_id)

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT conversation_id, title, created_at,
                   updated_at, agent_id
            FROM conversations
            WHERE user_id = ? AND agent_id = ?
            ORDER BY updated_at DESC
        """, (user_id, agent_id)).fetchall()

    return [dict(row) for row in rows]


def get_conversation(user_id, conversation_id, agent_id="main_chat"):
    agent_id = validate_agent_id(agent_id)

    with get_connection() as connection:
        conversation = connection.execute("""
            SELECT conversation_id, title, created_at,
                   updated_at, agent_id
            FROM conversations
            WHERE conversation_id = ?
              AND user_id = ?
              AND agent_id = ?
        """, (conversation_id, user_id, agent_id)).fetchone()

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


def delete_conversation(user_id, conversation_id, agent_id="main_chat"):
    agent_id = validate_agent_id(agent_id)

    with get_connection() as connection:
        cursor = connection.execute("""
            DELETE FROM conversations
            WHERE conversation_id = ?
              AND user_id = ?
              AND agent_id = ?
        """, (conversation_id, user_id, agent_id))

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
