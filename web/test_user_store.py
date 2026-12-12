import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from web import user_store


class TrackingConnection(sqlite3.Connection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.was_closed = False

    def close(self):
        self.was_closed = True
        super().close()


class UserStoreTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "test_users.db"

        self.database_patch = patch.object(
            user_store, "DATABASE_PATH", self.database_path
        )
        self.database_patch.start()

        user_store.init_db()

    def tearDown(self):
        self.database_patch.stop()
        self.temp_dir.cleanup()

    def test_user_table_is_created(self):
        with user_store.get_connection() as connection:
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(users)"
                )
            }

        self.assertIn("id", columns)
        self.assertIn("provider", columns)
        self.assertIn("provider_subject", columns)
        self.assertIn("email", columns)

    def test_upsert_and_retrieve_user(self):
        created = user_store.upsert_user(
            "google",
            "subject-1",
            email="user@example.com",
            email_verified=True,
            name="Test User",
        )

        self.assertEqual(created["provider"], "google")
        self.assertEqual(created["provider_subject"], "subject-1")
        self.assertEqual(created["email"], "user@example.com")
        self.assertEqual(created["email_verified"], 1)
        self.assertEqual(created["name"], "Test User")

        retrieved = user_store.get_user("google", "subject-1")
        self.assertEqual(retrieved["id"], created["id"])

    def test_upsert_updates_existing_user_without_erasing_name(self):
        original = user_store.upsert_user(
            "google",
            "subject-2",
            email="old@example.com",
            name="Original Name",
        )

        updated = user_store.upsert_user(
            "google",
            "subject-2",
            email="new@example.com",
            email_verified=True,
            name=None,
        )

        self.assertEqual(updated["id"], original["id"])
        self.assertEqual(updated["email"], "new@example.com")
        self.assertEqual(updated["email_verified"], 1)
        self.assertEqual(updated["name"], "Original Name")

    def test_update_profile(self):
        user_store.upsert_user(
            "google", "subject-3", email="profile@example.com"
        )

        updated = user_store.update_profile(
            "google",
            "subject-3",
            "Updated Name",
            "updated_user",
            "2003-05-15",
        )

        self.assertIsNotNone(updated)
        self.assertEqual(updated["name"], "Updated Name")
        self.assertEqual(updated["username"], "updated_user")
        self.assertEqual(updated["date_of_birth"], "2003-05-15")

    def test_update_profile_returns_none_for_missing_user(self):
        result = user_store.update_profile(
            "google",
            "missing-subject",
            "Name",
            "username",
            "2000-01-01",
        )

        self.assertIsNone(result)

    def test_failed_transaction_rolls_back(self):
        user_store.upsert_user(
            "google", "subject-4", email="rollback@example.com"
        )

        with self.assertRaises(sqlite3.IntegrityError):
            with user_store.get_connection() as connection:
                connection.execute(
                    """
                    INSERT INTO users (
                        provider, provider_subject,
                        created_at, last_login
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        "google",
                        "subject-4",
                        "2026-01-01T00:00:00+00:00",
                        "2026-01-01T00:00:00+00:00",
                    ),
                )

        retrieved = user_store.get_user("google", "subject-4")
        self.assertEqual(retrieved["email"], "rollback@example.com")

    def test_user_store_operations_close_connections(self):
        original_connect = sqlite3.connect
        tracked_connections = []

        def tracked_connect(*args, **kwargs):
            kwargs["factory"] = TrackingConnection
            connection = original_connect(*args, **kwargs)
            tracked_connections.append(connection)
            return connection

        with patch.object(
            user_store.sqlite3,
            "connect",
            side_effect=tracked_connect,
        ):
            user_store.get_user("google", "subject-4")

        self.assertTrue(tracked_connections)
        self.assertTrue(
            all(connection.was_closed for connection in tracked_connections),
            "user_store operation left a SQLite connection open",
        )



    def test_update_profile_does_not_modify_another_subject(self):
        user_store.upsert_user(
            "google", "subject-1", name="First User"
        )
        user_store.upsert_user(
            "google", "subject-2", name="Second User"
        )

        user_store.update_profile(
            "google",
            "subject-1",
            "Updated First User",
            "updated_first",
            "2000-01-01",
        )

        other_user = user_store.get_user("google", "subject-2")

        self.assertEqual(other_user["name"], "Second User")
        self.assertIsNone(other_user["username"])
        self.assertIsNone(other_user["date_of_birth"])

    def test_update_profile_does_not_modify_another_provider(self):
        user_store.upsert_user(
            "google", "same-subject", name="Google User"
        )
        user_store.upsert_user(
            "apple", "same-subject", name="Apple User"
        )

        user_store.update_profile(
            "google",
            "same-subject",
            "Updated Google User",
            "updated_google",
            "2001-02-03",
        )

        other_user = user_store.get_user("apple", "same-subject")

        self.assertEqual(other_user["name"], "Apple User")
        self.assertIsNone(other_user["username"])
        self.assertIsNone(other_user["date_of_birth"])


if __name__ == "__main__":
    unittest.main()
