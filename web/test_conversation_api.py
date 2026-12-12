import unittest
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from web import api_server, conversation_store


class AgentConversationAPITests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(api_server.app)

    def setUp(self):
        self.auth_patch = patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7
        )
        self.auth_patch.start()

    def tearDown(self):
        self.auth_patch.stop()

    def test_list_conversations_defaults_to_main_chat(self):
        with patch.object(
            api_server,
            "list_conversations",
            return_value=[]
        ) as mock_list:
            response = self.client.get("/api/conversations")

        self.assertEqual(response.status_code, 200)
        mock_list.assert_called_once_with(7, "main_chat")

    def test_list_conversations_filters_by_agent(self):
        with patch.object(
            api_server,
            "list_conversations",
            return_value=[]
        ) as mock_list:
            response = self.client.get(
                "/api/conversations?agent_id=coding_agent"
            )

        self.assertEqual(response.status_code, 200)
        mock_list.assert_called_once_with(7, "coding_agent")

    def test_list_conversations_rejects_invalid_agent(self):
        response = self.client.get(
            "/api/conversations?agent_id=unknown_agent"
        )

        self.assertEqual(response.status_code, 422)

    def test_get_conversation_defaults_to_main_chat(self):
        conversation = {
            "conversation_id": "chat-1",
            "title": "Main Chat",
            "messages": []
        }

        with patch.object(
            api_server,
            "get_conversation",
            return_value=conversation
        ) as mock_get:
            response = self.client.get(
                "/api/conversations/chat-1"
            )

        self.assertEqual(response.status_code, 200)
        mock_get.assert_called_once_with(7, "chat-1", "main_chat")

    def test_get_conversation_uses_agent_scope(self):
        conversation = {
            "conversation_id": "coding-1",
            "title": "Coding Session",
            "messages": []
        }

        with patch.object(
            api_server,
            "get_conversation",
            return_value=conversation
        ) as mock_get:
            response = self.client.get(
                "/api/conversations/coding-1?agent_id=coding_agent"
            )

        self.assertEqual(response.status_code, 200)
        mock_get.assert_called_once_with(
            7, "coding-1", "coding_agent"
        )

    def test_get_conversation_rejects_invalid_agent(self):
        response = self.client.get(
            "/api/conversations/chat-1?agent_id=unknown_agent"
        )

        self.assertEqual(response.status_code, 422)

    def test_get_conversation_hides_other_agent_sessions(self):
        with patch.object(
            api_server,
            "get_conversation",
            return_value=None
        ):
            response = self.client.get(
                "/api/conversations/coding-1?agent_id=research_agent"
            )

        self.assertEqual(response.status_code, 404)

    def test_save_conversation_defaults_to_main_chat(self):
        with patch.object(
            api_server,
            "save_conversation",
            return_value=True
        ) as mock_save:
            response = self.client.post(
                "/api/conversations",
                json={
                    "conversation_id": "main-1",
                    "title": "Main Chat",
                    "messages": [
                        {"role": "user", "content": "Hello"}
                    ]
                }
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            mock_save.call_args.args,
            (
                7,
                "main-1",
                "Main Chat",
                [{"role": "user", "content": "Hello"}],
                "main_chat"
            )
        )

    def test_save_conversation_with_agent_id(self):
        with patch.object(
            api_server,
            "save_conversation",
            return_value=True
        ) as mock_save:
            response = self.client.post(
                "/api/conversations",
                json={
                    "conversation_id": "research-1",
                    "title": "Research Session",
                    "agent_id": "research_agent",
                    "messages": [
                        {"role": "user", "content": "Research AI"}
                    ]
                }
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            mock_save.call_args.args[-1],
            "research_agent"
        )

    def test_save_conversation_rejects_invalid_agent(self):
        response = self.client.post(
            "/api/conversations",
            json={
                "conversation_id": "invalid-1",
                "title": "Invalid Agent",
                "agent_id": "unknown_agent",
                "messages": [
                    {"role": "user", "content": "Hello"}
                ]
            }
        )

        self.assertEqual(response.status_code, 422)

    def test_delete_conversation_defaults_to_main_chat(self):
        with patch.object(
            api_server,
            "delete_conversation",
            return_value=True
        ) as mock_delete:
            response = self.client.delete(
                "/api/conversations/main-1"
            )

        self.assertEqual(response.status_code, 200)
        mock_delete.assert_called_once_with(
            7, "main-1", "main_chat"
        )

    def test_delete_conversation_uses_agent_scope(self):
        with patch.object(
            api_server,
            "delete_conversation",
            return_value=True
        ) as mock_delete:
            response = self.client.delete(
                "/api/conversations/coding-1?agent_id=coding_agent"
            )

        self.assertEqual(response.status_code, 200)
        mock_delete.assert_called_once_with(
            7, "coding-1", "coding_agent"
        )

    def test_delete_conversation_rejects_invalid_agent(self):
        response = self.client.delete(
            "/api/conversations/chat-1?agent_id=unknown_agent"
        )

        self.assertEqual(response.status_code, 422)


    def test_api_user_cannot_read_another_users_conversation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "conversation_test.db"

            with patch.object(
                conversation_store, "DATABASE_PATH", database_path
            ):
                with sqlite3.connect(database_path) as connection:
                    connection.execute("""
                        CREATE TABLE users (
                            id INTEGER PRIMARY KEY
                        )
                    """)
                    connection.execute(
                        "INSERT INTO users (id) VALUES (7), (8)"
                    )
                connection.close()

                conversation_store.init_db()

                conversation_store.save_conversation(
                    7,
                    "owner-chat",
                    "User 7 private conversation",
                    [{"role": "user", "content": "Private message"}],
                )

                with patch.object(
                    api_server,
                    "authenticated_user_id",
                    return_value=8,
                ):
                    response = self.client.get(
                        "/api/conversations/owner-chat"
                    )

                self.assertEqual(response.status_code, 404)

                owner_record = conversation_store.get_conversation(
                    7, "owner-chat"
                )
                self.assertIsNotNone(owner_record)
                self.assertEqual(
                    owner_record["messages"][0]["content"],
                    "Private message",
                )

    def test_api_user_cannot_delete_another_users_conversation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "conversation_test.db"

            with patch.object(
                conversation_store, "DATABASE_PATH", database_path
            ):
                with sqlite3.connect(database_path) as connection:
                    connection.execute("""
                        CREATE TABLE users (
                            id INTEGER PRIMARY KEY
                        )
                    """)
                    connection.execute(
                        "INSERT INTO users (id) VALUES (7), (8)"
                    )
                connection.close()

                conversation_store.init_db()

                conversation_store.save_conversation(
                    7,
                    "owner-chat",
                    "User 7 private conversation",
                    [{"role": "user", "content": "Private message"}],
                )

                with patch.object(
                    api_server,
                    "authenticated_user_id",
                    return_value=8,
                ):
                    response = self.client.delete(
                        "/api/conversations/owner-chat"
                    )

                self.assertEqual(response.status_code, 404)

                owner_record = conversation_store.get_conversation(
                    7, "owner-chat"
                )
                self.assertIsNotNone(owner_record)
                self.assertEqual(
                    owner_record["messages"][0]["content"],
                    "Private message",
                )


if __name__ == "__main__":
    unittest.main()
