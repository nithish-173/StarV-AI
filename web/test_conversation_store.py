import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from web import conversation_store


class ConversationStoreTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "test.db"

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
            connection.executemany(
                "INSERT INTO users (id) VALUES (?)",
                [(1,), (2,)]
            )

        conversation_store.init_db()

    def tearDown(self):
        self.database_patch.stop()
        self.temp_dir.cleanup()

    def test_save_and_retrieve_conversation(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"}
        ]

        saved = conversation_store.save_conversation(
            1, "conversation-1", "Test Chat", messages
        )

        self.assertTrue(saved)

        result = conversation_store.get_conversation(
            1, "conversation-1"
        )

        self.assertIsNotNone(result)
        self.assertEqual(result["title"], "Test Chat")
        self.assertEqual(
            [message["content"] for message in result["messages"]],
            ["Hello", "Hi there"]
        )

    def test_messages_are_returned_in_position_order(self):
        messages = [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "Second"},
            {"role": "user", "content": "Third"}
        ]

        conversation_store.save_conversation(
            1, "ordered-chat", "Ordered Chat", messages
        )

        result = conversation_store.get_conversation(
            1, "ordered-chat"
        )

        self.assertEqual(
            [message["content"] for message in result["messages"]],
            ["First", "Second", "Third"]
        )

    def test_conversation_is_hidden_from_other_users(self):
        conversation_store.save_conversation(
            1,
            "private-chat",
            "Private Chat",
            [{"role": "user", "content": "Secret"}]
        )

        self.assertIsNone(
            conversation_store.get_conversation(2, "private-chat")
        )

        self.assertEqual(
            conversation_store.list_conversations(2),
            []
        )

    def test_other_user_cannot_overwrite_conversation(self):
        conversation_store.save_conversation(
            1,
            "owned-chat",
            "Original",
            [{"role": "user", "content": "Original message"}]
        )

        updated = conversation_store.save_conversation(
            2,
            "owned-chat",
            "Modified",
            [{"role": "user", "content": "Modified message"}]
        )

        self.assertFalse(updated)

        result = conversation_store.get_conversation(
            1, "owned-chat"
        )

        self.assertEqual(result["title"], "Original")
        self.assertEqual(
            result["messages"][0]["content"],
            "Original message"
        )

    def test_owner_can_update_existing_conversation(self):
        conversation_store.save_conversation(
            1,
            "update-chat",
            "Old Title",
            [{"role": "user", "content": "Old message"}]
        )

        updated = conversation_store.save_conversation(
            1,
            "update-chat",
            "New Title",
            [
                {"role": "user", "content": "New message"},
                {"role": "assistant", "content": "New response"}
            ]
        )

        self.assertTrue(updated)

        result = conversation_store.get_conversation(
            1, "update-chat"
        )

        self.assertEqual(result["title"], "New Title")
        self.assertEqual(len(result["messages"]), 2)
        self.assertEqual(
            result["messages"][0]["content"],
            "New message"
        )

    def test_delete_conversation_removes_its_messages(self):
        conversation_store.save_conversation(
            1,
            "delete-chat",
            "Delete Chat",
            [{"role": "user", "content": "Delete me"}]
        )

        deleted = conversation_store.delete_conversation(
            1, "delete-chat"
        )

        self.assertTrue(deleted)
        self.assertIsNone(
            conversation_store.get_conversation(1, "delete-chat")
        )

        with conversation_store.get_connection() as connection:
            count = connection.execute("""
                SELECT COUNT(*)
                FROM conversation_messages
                WHERE conversation_id = ?
            """, ("delete-chat",)).fetchone()[0]

        self.assertEqual(count, 0)

    def test_failed_message_insert_rolls_back_previous_messages(self):
        conversation_store.save_conversation(
            1,
            "rollback-chat",
            "Original Chat",
            [{"role": "user", "content": "Keep this message"}]
        )

        with self.assertRaises(sqlite3.IntegrityError):
            conversation_store.save_conversation(
                1,
                "rollback-chat",
                "Changed Chat",
                [{"role": "invalid", "content": "This must fail"}]
            )

        result = conversation_store.get_conversation(
            1, "rollback-chat"
        )

        self.assertEqual(result["title"], "Original Chat")
        self.assertEqual(len(result["messages"]), 1)
        self.assertEqual(
            result["messages"][0]["content"],
            "Keep this message"
        )

    def test_database_schema_contains_expected_tables_and_indexes(self):
        schema = conversation_store.database_schema()
        names = {item["name"] for item in schema}

        self.assertIn("conversations", names)
        self.assertIn("conversation_messages", names)
        self.assertIn("idx_conversations_user_updated", names)
        self.assertIn("idx_messages_conversation_position", names)


if __name__ == "__main__":
    unittest.main()
