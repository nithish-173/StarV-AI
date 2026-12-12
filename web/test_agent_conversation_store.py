import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from web import conversation_store


class AgentConversationStoreTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "agents.db"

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

    def test_save_conversations_for_different_agents(self):
        coding_saved = conversation_store.save_conversation(
            1, "coding-1", "Coding", 
            [{"role": "user", "content": "Python"}],
            "coding_agent"
        )

        research_saved = conversation_store.save_conversation(
            1, "research-1", "Research",
            [{"role": "user", "content": "AI research"}],
            "research_agent"
        )

        self.assertTrue(coding_saved)
        self.assertTrue(research_saved)

    def test_list_conversations_is_agent_scoped(self):
        conversation_store.save_conversation(
            1, "coding-1", "Coding", [], "coding_agent"
        )
        conversation_store.save_conversation(
            1, "research-1", "Research", [], "research_agent"
        )

        coding = conversation_store.list_conversations(
            1, "coding_agent"
        )
        research = conversation_store.list_conversations(
            1, "research_agent"
        )

        self.assertEqual(
            [item["conversation_id"] for item in coding],
            ["coding-1"]
        )
        self.assertEqual(
            [item["conversation_id"] for item in research],
            ["research-1"]
        )

    def test_get_conversation_rejects_wrong_agent(self):
        conversation_store.save_conversation(
            1,
            "coding-1",
            "Coding",
            [{"role": "user", "content": "Private coding history"}],
            "coding_agent"
        )

        self.assertIsNone(
            conversation_store.get_conversation(
                1, "coding-1", "research_agent"
            )
        )

    def test_get_conversation_returns_correct_agent(self):
        conversation_store.save_conversation(
            1, "coding-1", "Coding",
            [{"role": "user", "content": "Python"}],
            "coding_agent"
        )

        result = conversation_store.get_conversation(
            1, "coding-1", "coding_agent"
        )

        self.assertIsNotNone(result)
        self.assertEqual(result["agent_id"], "coding_agent")
        self.assertEqual(
            result["messages"][0]["content"],
            "Python"
        )

    def test_same_conversation_id_cannot_cross_agent_boundary(self):
        conversation_store.save_conversation(
            1, "shared-id", "Coding",
            [{"role": "user", "content": "Original"}],
            "coding_agent"
        )

        saved = conversation_store.save_conversation(
            1, "shared-id", "Research",
            [{"role": "user", "content": "Overwrite attempt"}],
            "research_agent"
        )

        self.assertFalse(saved)

        original = conversation_store.get_conversation(
            1, "shared-id", "coding_agent"
        )

        self.assertEqual(original["title"], "Coding")
        self.assertEqual(
            original["messages"][0]["content"],
            "Original"
        )

    def test_delete_conversation_is_agent_scoped(self):
        conversation_store.save_conversation(
            1, "coding-1", "Coding", [], "coding_agent"
        )

        wrong_agent_delete = conversation_store.delete_conversation(
            1, "coding-1", "research_agent"
        )

        self.assertFalse(wrong_agent_delete)

        correct_agent_delete = conversation_store.delete_conversation(
            1, "coding-1", "coding_agent"
        )

        self.assertTrue(correct_agent_delete)

    def test_agent_conversation_is_hidden_from_other_users(self):
        conversation_store.save_conversation(
            1, "coding-1", "Coding",
            [{"role": "user", "content": "Private"}],
            "coding_agent"
        )

        self.assertIsNone(
            conversation_store.get_conversation(
                2, "coding-1", "coding_agent"
            )
        )

        self.assertEqual(
            conversation_store.list_conversations(
                2, "coding_agent"
            ),
            []
        )

    def test_existing_default_behavior_remains_main_chat(self):
        conversation_store.save_conversation(
            1, "main-1", "Main Chat",
            [{"role": "user", "content": "Hello"}]
        )

        result = conversation_store.get_conversation(
            1, "main-1"
        )

        self.assertEqual(result["agent_id"], "main_chat")

        self.assertEqual(
            len(conversation_store.list_conversations(1)),
            1
        )


if __name__ == "__main__":
    unittest.main()
