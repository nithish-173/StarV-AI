from datetime import datetime, timezone
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from web import conversation_store
from web import task_approval_store as approvals


class TaskApprovalStoreTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test.db"

        self.db_patch = patch.object(
            conversation_store,
            "DATABASE_PATH",
            self.db_path,
        )
        self.db_patch.start()

        with conversation_store.get_connection() as connection:
            connection.execute("""
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY,
                    provider TEXT NOT NULL,
                    provider_subject TEXT NOT NULL
                )
            """)

            connection.executemany(
                "INSERT INTO users (id, provider, provider_subject) VALUES (?, ?, ?)",
                [
                    (1, "test", "user-one"),
                    (2, "test", "user-two"),
                ],
            )

        approvals.init_db()

        self.plan = [
            {
                "step": 1,
                "action": "create_file",
                "path": "example.txt",
            }
        ]

    def tearDown(self):
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def test_create_and_retrieve_approval(self):
        approval_id = approvals.create_approval(
            1,
            "Create a file",
            self.plan,
        )

        record = approvals.get_approval(1, approval_id)

        self.assertIsNotNone(record)
        self.assertEqual(record["user_id"], 1)
        self.assertEqual(record["status"], "pending")
        self.assertEqual(record["execution_plan"], self.plan)
        self.assertIsNone(record["executed_at"])

    def test_approval_is_hidden_from_other_users(self):
        approval_id = approvals.create_approval(
            1,
            "Create a file",
            self.plan,
        )

        self.assertIsNone(
            approvals.get_approval(2, approval_id)
        )

    def test_unique_approval_ids(self):
        first = approvals.create_approval(
            1, "Task one", self.plan
        )
        second = approvals.create_approval(
            1, "Task two", self.plan
        )

        self.assertNotEqual(first, second)

    def test_invalid_user_ids_are_rejected(self):
        for user_id in (0, -1, "1", True, False):
            with self.subTest(user_id=user_id):
                with self.assertRaises(ValueError):
                    approvals.create_approval(
                        user_id,
                        "Test task",
                        self.plan,
                    )

    def test_invalid_task_description_is_rejected(self):
        for description in ("", "   ", None):
            with self.subTest(description=description):
                with self.assertRaises(ValueError):
                    approvals.create_approval(
                        1,
                        description,
                        self.plan,
                    )

    def test_invalid_execution_plan_is_rejected(self):
        for plan in ([], None, {}, ["invalid"]):
            with self.subTest(plan=plan):
                with self.assertRaises(ValueError):
                    approvals.create_approval(
                        1,
                        "Test task",
                        plan,
                    )

    def test_missing_database_user_is_rejected(self):
        with self.assertRaises(Exception):
            approvals.create_approval(
                999,
                "Test task",
                self.plan,
            )

    def test_approval_lifecycle(self):
        approval_id = approvals.create_approval(
            1,
            "Create a file",
            self.plan,
        )

        self.assertTrue(
            approvals.transition_approval(
                1, approval_id, "pending", "approved"
            )
        )

        self.assertTrue(
            approvals.transition_approval(
                1, approval_id, "approved", "executing"
            )
        )

        self.assertTrue(
            approvals.transition_approval(
                1, approval_id, "executing", "completed"
            )
        )

        record = approvals.get_approval(1, approval_id)

        self.assertEqual(record["status"], "completed")
        self.assertIsNotNone(record["executed_at"])

    def test_execution_timestamp_is_set_when_execution_starts(self):
        approval_id = approvals.create_approval(
            1, "Create a file", self.plan
        )

        self.assertTrue(
            approvals.transition_approval(
                1, approval_id, "pending", "approved"
            )
        )
        self.assertTrue(
            approvals.transition_approval(
                1, approval_id, "approved", "executing"
            )
        )

        executing_record = approvals.get_approval(1, approval_id)
        execution_started_at = executing_record["executed_at"]

        self.assertIsNotNone(execution_started_at)

        self.assertTrue(
            approvals.transition_approval(
                1, approval_id, "executing", "completed"
            )
        )

        completed_record = approvals.get_approval(1, approval_id)
        self.assertEqual(
            completed_record["executed_at"],
            execution_started_at,
        )

    def test_feedback_is_preserved_when_transition_has_no_new_feedback(self):
        approval_id = approvals.create_approval(
            1, "Create a file", self.plan
        )

        self.assertTrue(
            approvals.transition_approval(
                1,
                approval_id,
                "pending",
                "approved",
                feedback="Reviewed and approved.",
            )
        )

        self.assertTrue(
            approvals.transition_approval(
                1, approval_id, "approved", "executing"
            )
        )

        record = approvals.get_approval(1, approval_id)
        self.assertEqual(
            record["feedback"],
            "Reviewed and approved.",
        )

    def test_duplicate_transition_is_rejected(self):
        approval_id = approvals.create_approval(
            1, "Create a file", self.plan
        )

        self.assertTrue(
            approvals.transition_approval(
                1, approval_id, "pending", "approved"
            )
        )

        self.assertFalse(
            approvals.transition_approval(
                1, approval_id, "pending", "approved"
            )
        )

    def test_other_user_cannot_transition_approval(self):
        approval_id = approvals.create_approval(
            1, "Create a file", self.plan
        )

        self.assertFalse(
            approvals.transition_approval(
                2, approval_id, "pending", "approved"
            )
        )

        self.assertEqual(
            approvals.get_approval(1, approval_id)["status"],
            "pending",
        )

    def test_invalid_status_transition_is_rejected(self):
        approval_id = approvals.create_approval(
            1, "Create a file", self.plan
        )

        with self.assertRaises(ValueError):
            approvals.transition_approval(
                1, approval_id, "pending", "completed"
            )

    def test_rejection_and_feedback(self):
        approval_id = approvals.create_approval(
            1, "Create a file", self.plan
        )

        self.assertTrue(
            approvals.transition_approval(
                1,
                approval_id,
                "pending",
                "rejected",
                feedback="Not approved.",
            )
        )

        record = approvals.get_approval(1, approval_id)

        self.assertEqual(record["status"], "rejected")
        self.assertEqual(record["feedback"], "Not approved.")

    def test_completed_approval_cannot_execute_again(self):
        approval_id = approvals.create_approval(
            1, "Create a file", self.plan
        )

        approvals.transition_approval(
            1, approval_id, "pending", "approved"
        )
        approvals.transition_approval(
            1, approval_id, "approved", "executing"
        )
        approvals.transition_approval(
            1, approval_id, "executing", "completed"
        )

        self.assertFalse(
            approvals.transition_approval(
                1, approval_id, "approved", "executing"
            )
        )


    def test_release_execution_claim_returns_approval_to_approved(self):
        approval_id = approvals.create_approval(
            1, "Create a file", self.plan
        )

        approvals.transition_approval(
            1, approval_id, "pending", "approved",
            feedback="Approved by user.",
        )
        approvals.transition_approval(
            1, approval_id, "approved", "executing"
        )

        self.assertTrue(
            approvals.release_execution_claim(1, approval_id)
        )

        record = approvals.get_approval(1, approval_id)

        self.assertEqual(record["status"], "approved")
        self.assertIsNone(record["executed_at"])
        self.assertEqual(record["feedback"], "Approved by user.")

    def test_other_user_cannot_release_execution_claim(self):
        approval_id = approvals.create_approval(
            1, "Create a file", self.plan
        )

        approvals.transition_approval(
            1, approval_id, "pending", "approved"
        )
        approvals.transition_approval(
            1, approval_id, "approved", "executing"
        )

        self.assertFalse(
            approvals.release_execution_claim(2, approval_id)
        )

        record = approvals.get_approval(1, approval_id)
        self.assertEqual(record["status"], "executing")
        self.assertIsNotNone(record["executed_at"])

    def test_non_executing_approval_cannot_be_released(self):
        approval_id = approvals.create_approval(
            1, "Create a file", self.plan
        )

        self.assertFalse(
            approvals.release_execution_claim(1, approval_id)
        )

        record = approvals.get_approval(1, approval_id)
        self.assertEqual(record["status"], "pending")
        self.assertIsNone(record["executed_at"])


    def test_create_and_retrieve_agent_conversation_metadata(self):
        approval_id = approvals.create_approval(
            1,
            "Create a file",
            self.plan,
            agent_id="coding_agent",
            conversation_id="coding-conversation-123",
        )

        record = approvals.get_approval(1, approval_id)

        self.assertEqual(record["agent_id"], "coding_agent")
        self.assertEqual(
            record["conversation_id"],
            "coding-conversation-123",
        )

    def test_init_db_migrates_existing_approval_table(self):
        now = datetime.now(timezone.utc).isoformat()

        with conversation_store.get_connection() as connection:
            connection.execute("DROP TABLE task_approvals")

            connection.execute("""
                CREATE TABLE task_approvals (
                    approval_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    task_description TEXT NOT NULL,
                    execution_plan TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    feedback TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    executed_at TEXT,
                    FOREIGN KEY (user_id)
                        REFERENCES users(id)
                        ON DELETE CASCADE
                )
            """)

            connection.execute("""
                INSERT INTO task_approvals (
                    approval_id,
                    user_id,
                    task_description,
                    execution_plan,
                    status,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                "legacy-approval-123",
                1,
                "Legacy task",
                '[{"action":"create_file"}]',
                "pending",
                now,
                now,
            ))

        approvals.init_db()

        record = approvals.get_approval(1, "legacy-approval-123")

        self.assertIsNotNone(record)
        self.assertEqual(record["task_description"], "Legacy task")
        self.assertEqual(record["agent_id"], "main_chat")
        self.assertIsNone(record["conversation_id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

