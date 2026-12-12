import sqlite3
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from agent.memory_integration import MemoryIntegration
from learning.knowledge_promotion import KnowledgePromotionManager
from learning.self_improvement import SelfImprovement
from learning.unknown_question_manager import UnknownQuestionManager
from orchestrator import self_development_approval
from orchestrator.change_set_manager import ChangeSetManager
from orchestrator.self_development_backup_manager import (
    SelfDevelopmentBackupManager,
)
from orchestrator.self_development_engine import SelfDevelopmentEngine
from orchestrator.self_development_executor import SelfDevelopmentExecutor
from web import api_server


class SelfDevelopmentAPITests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(api_server.app)

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(prefix="starv_sd_api_")
        self.root = Path(self.temp_dir.name) / "proj"
        self.root.mkdir()
        (self.root / "safe_mod.py").write_text("X = 10\n", encoding="utf-8")

        self.db_path = Path(self.temp_dir.name) / "api_sd.db"
        self.engine = SelfDevelopmentEngine(project_root=self.root)
        self.csm = ChangeSetManager(project_root=self.root, engine=self.engine)
        self.backup_mgr = SelfDevelopmentBackupManager(
            project_root=self.root, change_set_manager=self.csm
        )
        self.executor = SelfDevelopmentExecutor(
            project_root=self.root,
            change_set_manager=self.csm,
            backup_manager=self.backup_mgr,
        )
        self.uq = UnknownQuestionManager(
            queue_file=Path(self.temp_dir.name) / "uq_queue.json"
        )
        self.kfile = Path(self.temp_dir.name) / "knowledge.json"
        self.kfile.write_text('{"topics": []}\n', encoding="utf-8")
        self.mem = MemoryIntegration(memory_dir=Path(self.temp_dir.name) / "mem")
        self.promo = KnowledgePromotionManager(
            unknown_questions=self.uq,
            knowledge_file=self.kfile,
            memory_integration=self.mem,
        )
        self.si = SelfImprovement(
            history_file=Path(self.temp_dir.name) / "si_hist.json"
        )
        self.si.record_result("Eval V2", True, score=91, feedback=["Solid"])

        self.patchers = [
            patch.object(api_server, "authenticated_user_id", return_value=7),
            patch(
                "orchestrator.self_development_approval.get_connection",
                self._get_connection,
            ),
            patch(
                "orchestrator.self_development_backup_manager.get_connection",
                self._get_connection,
            ),
            patch.object(
                api_server.jarvis_orchestrator,
                "self_development_engine",
                self.engine,
            ),
            patch.object(api_server, "sd_change_set_manager", self.csm),
            patch.object(api_server, "sd_backup_manager", self.backup_mgr),
            patch.object(api_server, "sd_executor", self.executor),
            patch.object(api_server, "sd_knowledge_promotion", self.promo),
            patch.object(api_server, "sd_self_improvement", self.si),
        ]
        for patcher in self.patchers:
            patcher.start()

        with self._get_connection() as conn:
            conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY)")
            conn.execute("INSERT INTO users (id) VALUES (7)")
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

    def test_requires_authentication(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            side_effect=api_server.HTTPException(status_code=401, detail="Auth required"),
        ):
            self.assertEqual(self.client.post("/api/self-development/inspect").status_code, 401)
            self.assertEqual(self.client.post("/api/self-development/voice-start", json={"instruction": "Start update"}).status_code, 401)
            self.assertEqual(self.client.get("/api/self-development/approvals").status_code, 401)
            self.assertEqual(self.client.get("/api/learning/unknown-questions").status_code, 401)

    def test_full_self_development_and_knowledge_promotion_api_flow(self):
        inspect_res = self.client.post("/api/self-development/inspect", json={"max_files": 50})
        self.assertEqual(inspect_res.status_code, 200)
        self.assertEqual(inspect_res.json()["data"]["python_files_inspected"], 1)

        # Protected target must be blocked (403)
        blocked_res = self.client.post(
            "/api/self-development/plan",
            json={"request": "Edit model", "target_files": ["ai_core/starv_llm_v1.pt"]},
        )
        self.assertEqual(blocked_res.status_code, 403)

        # Stage safe change-set
        plan_res = self.client.post(
            "/api/self-development/plan",
            json={
                "request": "Update X to 20",
                "target_files": ["safe_mod.py"],
                "proposed_changes": [{"path": "safe_mod.py", "content": "X = 20\n"}],
            },
        )
        self.assertEqual(plan_res.status_code, 200)
        body = plan_res.json()
        approval_id = body["approval_id"]
        cs = body["change_set"]
        fp = cs["change_set_sha256"]

        self.assertEqual(len(self.client.get("/api/self-development/approvals").json()["approvals"]), 1)

        # Approve -> Backup -> Execute -> Rollback
        self.assertEqual(
            self.client.post(
                f"/api/self-development/approvals/{approval_id}/approve",
                json={"expected_fingerprint": fp},
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.post(
                f"/api/self-development/approvals/{approval_id}/backup",
                json={"change_set": cs},
            ).status_code,
            200,
        )
        exec_res = self.client.post(
            f"/api/self-development/approvals/{approval_id}/execute",
            json={"change_set": cs},
        )
        self.assertEqual(exec_res.status_code, 200)
        self.assertEqual((self.root / "safe_mod.py").read_text(encoding="utf-8"), "X = 20\n")

        rb_res = self.client.post(
            f"/api/self-development/approvals/{approval_id}/rollback",
            json={"expected_fingerprint": fp},
        )
        self.assertEqual(rb_res.status_code, 200)
        self.assertEqual((self.root / "safe_mod.py").read_text(encoding="utf-8"), "X = 10\n")

        # Learning promotion & summary routes
        item = self.uq.add_question("What is FlashAttention?")
        self.uq.mark_researched(item["id"], "IO-aware exact attention tiling.", confidence=0.95)
        self.assertEqual(len(self.client.get("/api/learning/unknown-questions").json()["questions"]), 1)
        promo_res = self.client.post(
            f"/api/learning/unknown-questions/{item['id']}/approve",
            json={"topic_name": "FlashAttention"},
        )
        self.assertEqual(promo_res.status_code, 200)
        self.assertEqual(promo_res.json()["status"], "promoted")

        summary_res = self.client.get("/api/learning/self-improvement/summary")
        self.assertEqual(summary_res.status_code, 200)
        self.assertEqual(summary_res.json()["performance"]["total"], 1)

    def test_voice_start_auto_triggers_inspect_and_plan_and_blocks_protected(self):
        voice_res = self.client.post(
            "/api/self-development/voice-start",
            json={"instruction": "Start self development update for safe_mod.py"},
        )
        self.assertEqual(voice_res.status_code, 200)
        body = voice_res.json()
        self.assertEqual(body["status"], "started")
        self.assertTrue(body["auto_started"])
        self.assertIn("safe_mod.py", body["matched_targets"])
        self.assertEqual(body["inspection"]["python_files_inspected"], 1)
        self.assertIn("safe_mod.py", body["plan"]["impact_analysis"])
        self.assertIn("Self-development update started", body["spoken_summary"])

        blocked_voice = self.client.post(
            "/api/self-development/voice-start",
            json={"instruction": "Update ai_core/starv_llm_v2.pt immediately"},
        )
        self.assertEqual(blocked_voice.status_code, 403)
        self.assertEqual(blocked_voice.json()["status"], "blocked")

    def test_normal_jarvis_execute_conversation_triggers_self_development(self):
        exec_res = self.client.post(
            "/api/execute",
            json={"message": "Start self development update on safe_mod.py", "history": []},
        )
        self.assertEqual(exec_res.status_code, 200)
        payload = exec_res.json()
        self.assertEqual(payload["status"], "success")
        self.assertEqual(payload["route"], "self_development")
        self.assertTrue(payload["data"]["auto_started"])
        self.assertIn("safe_mod.py", payload["data"]["matched_targets"])

        blocked_exec = self.client.post(
            "/api/execute",
            json={"message": "Self development update on ai_core/starv_llm_v2.pt", "history": []},
        )
        self.assertEqual(blocked_exec.status_code, 200)
        self.assertEqual(blocked_exec.json()["status"], "blocked")
        self.assertEqual(blocked_exec.json()["route"], "self_development")


if __name__ == "__main__":
    unittest.main()
