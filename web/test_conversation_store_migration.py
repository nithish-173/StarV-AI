import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from web import conversation_store


class ConversationStoreMigrationTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "legacy.db"

        self.database_patch = patch.object(
            conversation_store,
            "DATABASE_PATH",
            self.database_path
        )
        self.database_patch.start()

        with conversation_store.get_connection() as connection:
            connection.execute("""
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY
                )
            """)
            connection.execute(
                "INSERT INTO users (id) VALUES (1)"
            )

            # Simulate the existing production schema.
            connection.execute("""
                CREATE TABLE conversations (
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
                CREATE TABLE conversation_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    role TEXT NOT NULL
                        CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(conversation_id)
                        ON DELETE CASCADE,
                    UNIQUE (conversation_id, position)
                )
            """)

            connection.execute("""
                INSERT INTO conversations (
                    conversation_id, user_id, title,
                    created_at, updated_at
                )
                VALUES (
                    'legacy-chat', 1, 'Legacy Chat',
                    '2026-11-01T10:00:00+00:00',
                    '2026-11-01T10:05:00+00:00'
                )
            """)

            connection.execute("""
                INSERT INTO conversation_messages (
                    conversation_id, position, role, content, created_at
                )
                VALUES (
                    'legacy-chat', 0, 'user', 'Old message',
                    '2026-11-01T10:00:00+00:00'
                )
            """)

    def tearDown(self):
        self.database_patch.stop()
        self.temp_dir.cleanup()

    def test_migration_adds_agent_id_without_losing_legacy_data(self):
        conversation_store.init_db()

        with conversation_store.get_connection() as connection:
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(conversations)"
                )
            }

            self.assertIn("agent_id", columns)

            row = connection.execute("""
                SELECT conversation_id, user_id, title, agent_id,
                       created_at, updated_at
                FROM conversations
                WHERE conversation_id = 'legacy-chat'
            """).fetchone()

            message = connection.execute("""
                SELECT role, content
                FROM conversation_messages
                WHERE conversation_id = 'legacy-chat'
            """).fetchone()

        self.assertEqual(row["conversation_id"], "legacy-chat")
        self.assertEqual(row["user_id"], 1)
        self.assertEqual(row["title"], "Legacy Chat")
        self.assertEqual(row["agent_id"], "main_chat")
        self.assertEqual(
            row["created_at"],
            "2026-11-01T10:00:00+00:00"
        )
        self.assertEqual(
            row["updated_at"],
            "2026-11-01T10:05:00+00:00"
        )
        self.assertEqual(message["role"], "user")
        self.assertEqual(message["content"], "Old message")

    def test_migration_is_safe_to_run_multiple_times(self):
        conversation_store.init_db()
        conversation_store.init_db()

        with conversation_store.get_connection() as connection:
            columns = [
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(conversations)"
                )
            ]

        self.assertEqual(columns.count("agent_id"), 1)


if __name__ == "__main__":
    unittest.main()
