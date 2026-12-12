import json
import sqlite3
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from orchestrator import self_development_approval
from orchestrator.change_set_manager import ChangeSetManager
from orchestrator.self_development_backup_manager import (
    SelfDevelopmentBackupManager,
)


class DummyEngine:
    """Minimal engine for isolated ChangeSetManager tests."""

    @staticmethod
    def _is_protected(relative_path):
        return False


class TestSelfDevelopmentBackupIntegrity(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.project_root = Path(self.temp_dir.name) / "project"
        self.project_root.mkdir()

        self.database_path = Path(self.temp_dir.name) / "test.db"

        self.connection_patchers = [
            patch(
                "orchestrator.self_development_backup_manager.get_connection",
                self._get_connection,
            ),
            patch(
                "orchestrator.self_development_approval.get_connection",
                self._get_connection,
            ),
        ]

        for patcher in self.connection_patchers:
            patcher.start()

        with self._get_connection() as connection:
            connection.execute("""
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY
                )
            """)
            connection.executemany(
                "INSERT INTO users (id) VALUES (?)",
                [(1,), (2,)],
            )

        self_development_approval.init_db()

        self.source_file = self.project_root / "sample.txt"
        self.source_file.write_text("original", encoding="utf-8")

        self.change_set_manager = ChangeSetManager(
            project_root=self.project_root,
            engine=DummyEngine(),
        )

        self.backup_manager = SelfDevelopmentBackupManager(
            project_root=self.project_root,
            change_set_manager=self.change_set_manager,
        )

        self.change_set = self.change_set_manager.prepare_change_set([
            {
                "path": "sample.txt",
                "content": "updated",
            }
        ])

        self.fingerprint = self.change_set["change_set_sha256"]

        self.approval_id = self._create_approved_record(
            user_id=1,
            fingerprint=self.fingerprint,
        )

    @contextmanager
    def _get_connection(self):
        connection = sqlite3.connect(self.database_path, timeout=10)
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

    def _create_approved_record(self, user_id, fingerprint):
        approval_id = self_development_approval.create_approval(
            user_id,
            fingerprint,
        )

        approved = self_development_approval.approve_approval(
            user_id,
            approval_id,
            fingerprint,
        )

        self.assertTrue(approved)
        return approval_id

    def _create_backup(self):
        return self.backup_manager.create_verified_backup(
            1,
            self.approval_id,
            self.change_set,
        )

    def _backup_directory(self, result):
        return self.project_root / result["backup_directory"]

    def tearDown(self):
        for patcher in self.connection_patchers:
            patcher.stop()

        self.temp_dir.cleanup()

    def test_valid_approved_change_set_creates_verified_backup(self):
        result = self._create_backup()

        self.assertEqual(result["status"], "backup_verified")
        self.assertTrue(result["verified"])
        self.assertFalse(result["source_files_modified"])
        self.assertFalse(result["training_performed"])

        approval = self_development_approval.get_approval(
            1,
            self.approval_id,
        )
        self.assertEqual(approval["status"], "approved")

        self.assertEqual(
            self.source_file.read_text(encoding="utf-8"),
            "original",
        )

    def test_pending_approval_is_rejected(self):
        pending_id = self_development_approval.create_approval(
            1,
            self.fingerprint,
        )

        with self.assertRaises(PermissionError):
            self.backup_manager.create_verified_backup(
                1,
                pending_id,
                self.change_set,
            )

    def test_wrong_owner_is_rejected(self):
        with self.assertRaises(PermissionError):
            self.backup_manager.create_verified_backup(
                2,
                self.approval_id,
                self.change_set,
            )

    def test_fingerprint_mismatch_is_rejected(self):
        different_fingerprint = "a" * 64

        different_id = self._create_approved_record(
            1,
            different_fingerprint,
        )

        with self.assertRaises(PermissionError):
            self.backup_manager.create_verified_backup(
                1,
                different_id,
                self.change_set,
            )

    def test_backup_file_tampering_is_detected(self):
        result = self._create_backup()
        backup_directory = self._backup_directory(result)

        manifest_path = (
            backup_directory / self.backup_manager.MANIFEST_NAME
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        backup_name = next(
            entry["backup_file"]
            for entry in manifest["entries"]
            if entry["backup_file"]
        )

        (backup_directory / backup_name).write_bytes(b"tampered")

        with self.assertRaises(Exception):
            self.backup_manager.verify_backup(
                1,
                self.approval_id,
                expected_fingerprint=self.fingerprint,
            )

    def test_manifest_tampering_is_detected(self):
        result = self._create_backup()
        backup_directory = self._backup_directory(result)

        manifest_path = (
            backup_directory / self.backup_manager.MANIFEST_NAME
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["source_files_modified"] = True

        manifest_path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

        with self.assertRaises(Exception):
            self.backup_manager.verify_backup(
                1,
                self.approval_id,
                expected_fingerprint=self.fingerprint,
            )

    def test_pending_integrity_record_is_not_verified(self):
        result = self._create_backup()

        with self._get_connection() as connection:
            connection.execute(
                """
                UPDATE self_development_backup_records
                SET verification_status = 'pending'
                WHERE approval_id = ?
                """,
                (self.approval_id,),
            )

        with self.assertRaises(Exception):
            self.backup_manager.verify_backup(
                1,
                self.approval_id,
                expected_fingerprint=self.fingerprint,
            )

    def test_duplicate_backup_does_not_overwrite_existing_backup(self):
        result = self._create_backup()
        backup_directory = self._backup_directory(result)

        manifest_path = (
            backup_directory / self.backup_manager.MANIFEST_NAME
        )
        original_manifest = manifest_path.read_bytes()

        with self.assertRaises(Exception):
            self._create_backup()

        self.assertEqual(
            manifest_path.read_bytes(),
            original_manifest,
        )

    def test_rollback_conflict_does_not_modify_source_file(self):
        self._create_backup()

        self.source_file.write_text(
            "unexpected external change",
            encoding="utf-8",
        )
        original_conflicting_content = self.source_file.read_bytes()

        result = self.backup_manager.prepare_rollback(
            1,
            self.approval_id,
            expected_fingerprint=self.fingerprint,
        )

        self.assertEqual(result["status"], "rollback_prepared")
        self.assertFalse(result["all_checks_safe"])
        self.assertTrue(
            any(item["status"] == "conflict" for item in result["checks"])
        )

        self.assertEqual(
            self.source_file.read_bytes(),
            original_conflicting_content,
        )


if __name__ == "__main__":
    unittest.main()


