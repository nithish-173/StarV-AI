import sqlite3
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from agent.self_development_engine import (
    SelfDevelopmentEngine as AgentSelfDevelopmentEngine,
)
from orchestrator import self_development_approval
from orchestrator.change_set_manager import ChangeSetManager
from orchestrator.self_development_backup_manager import (
    SelfDevelopmentBackupManager,
)
from orchestrator.self_development_engine import SelfDevelopmentEngine
from orchestrator.self_development_executor import SelfDevelopmentExecutor


class SelfDevelopmentV2Tests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(prefix="starv_sdv2_")
        self.root = Path(self.temp_dir.name) / "proj"
        self.root.mkdir()
        self.db_path = Path(self.temp_dir.name) / "sdv2.db"

        self.patchers = [
            patch(
                "orchestrator.self_development_approval.get_connection",
                self._get_connection,
            ),
            patch(
                "orchestrator.self_development_backup_manager.get_connection",
                self._get_connection,
            ),
        ]
        for patcher in self.patchers:
            patcher.start()

        with self._get_connection() as conn:
            conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY)")
            conn.executemany("INSERT INTO users (id) VALUES (?)", [(1,), (2,)])

        self_development_approval.init_db()

    def tearDown(self):
        for patcher in self.patchers:
            patcher.stop()
        self.temp_dir.cleanup()

    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def test_consolidated_engine_and_expanded_protections(self):
        self.assertIs(AgentSelfDevelopmentEngine, SelfDevelopmentEngine)
        engine = SelfDevelopmentEngine(project_root=self.root)
        for path in [
            ".env",
            "data/personal_ai_users.db",
            "memory/multi_memory.json",
            "logs/checkpoints/test.json",
            "learning/dataset/foo.jsonl",
            "learning/evaluation/unknown_questions.json",
            "ai_core/starv_llm_v1.pt",
            "ai_core/starv_llm_v1_tokenizer.json",
        ]:
            self.assertTrue(engine._is_protected(path), f"Expected protected: {path}")

    def test_impact_analysis_and_end_to_end_apply_and_rollback(self):
        pkg = self.root / "pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        helper = pkg / "helper.py"
        caller = pkg / "caller.py"
        helper.write_text("VALUE = 1\n", encoding="utf-8")
        caller.write_text("from pkg.helper import VALUE\n", encoding="utf-8")

        engine = SelfDevelopmentEngine(project_root=self.root)
        plan = engine.create_plan("Update VALUE", target_files=["pkg/helper.py"])
        self.assertEqual(plan["status"], "draft_needs_review")
        self.assertIn(
            "pkg/caller.py",
            plan["impact_analysis"]["pkg/helper.py"]["downstream_dependents"],
        )

        csm = ChangeSetManager(project_root=self.root, engine=engine)
        backup_mgr = SelfDevelopmentBackupManager(
            project_root=self.root, change_set_manager=csm
        )
        executor = SelfDevelopmentExecutor(
            project_root=self.root,
            change_set_manager=csm,
            backup_manager=backup_mgr,
        )

        cs = csm.prepare_change_set([
            {"path": "pkg/helper.py", "content": "VALUE = 2\n"},
            {"path": "pkg/new_mod.py", "content": "ADDED = True\n"},
        ])
        fp = cs["change_set_sha256"]
        approval_id = self_development_approval.create_approval(
            1, fp, summary={"request": "Update VALUE", "file_count": 2}
        )

        # User 2 must not see or approve User 1's approval
        self.assertEqual(self_development_approval.list_approvals(2), [])
        self.assertFalse(self_development_approval.approve_approval(2, approval_id, fp))

        # Cannot apply without approval + verified backup
        with self.assertRaises(PermissionError):
            executor.execute_change_set(1, approval_id, cs)

        self.assertTrue(self_development_approval.approve_approval(1, approval_id, fp))
        listed = self_development_approval.list_approvals(1, status="approved")
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["summary"]["request"], "Update VALUE")

        backup_res = backup_mgr.create_verified_backup(1, approval_id, cs)
        self.assertEqual(backup_res["status"], "backup_verified")
        self.assertEqual(len(backup_mgr.list_backup_records(1)), 1)

        apply_res = executor.execute_change_set(1, approval_id, cs)
        self.assertEqual(apply_res["status"], "applied")
        self.assertEqual(helper.read_text(encoding="utf-8"), "VALUE = 2\n")
        self.assertTrue((pkg / "new_mod.py").is_file())

        # Single-use guard: second execution must fail
        with self.assertRaises(PermissionError):
            executor.execute_change_set(1, approval_id, cs)

        # Controlled rollback restores original & removes created file
        rb_res = executor.rollback_change_set(1, approval_id, expected_fingerprint=fp)
        self.assertEqual(rb_res["status"], "rolled_back")
        self.assertEqual(helper.read_text(encoding="utf-8"), "VALUE = 1\n")
        self.assertFalse((pkg / "new_mod.py").exists())

        event_types = [
            e["event_type"]
            for e in self_development_approval.get_approval_events(1, approval_id)
        ]
        self.assertEqual(
            event_types, ["created", "approved", "consumed", "applied", "rolled_back"]
        )


if __name__ == "__main__":
    unittest.main()
