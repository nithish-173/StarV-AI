import unittest

from orchestrator.jarvis_orchestrator import JarvisOrchestrator


class JarvisOrchestratorNormalizationTests(unittest.TestCase):

    def setUp(self):
        self.orchestrator = JarvisOrchestrator.__new__(
            JarvisOrchestrator
        )

    def test_prepare_request_returns_plan_without_execution(self):
        from unittest.mock import Mock

        orchestrator = JarvisOrchestrator.__new__(
            JarvisOrchestrator
        )

        orchestrator.agent = Mock()
        orchestrator.ai = Mock()

        plan = [
            {
                "step": 1,
                "action": "create_file",
                "path": "example.txt",
            }
        ]

        orchestrator.agent.understand.return_value = {
            "intent": "create_file"
        }
        orchestrator.agent.plan.return_value = plan

        result = orchestrator.prepare_request(
            "Create example.txt"
        )

        self.assertEqual(result["status"], "pending_approval")
        self.assertEqual(result["route"], "action")
        self.assertEqual(result["data"]["plan"], plan)
        orchestrator.agent.execute.assert_not_called()
        orchestrator.ai.answer.assert_not_called()

    def test_prepare_request_preserves_conversation_routing(self):
        from unittest.mock import Mock

        orchestrator = JarvisOrchestrator.__new__(
            JarvisOrchestrator
        )

        orchestrator.agent = Mock()
        orchestrator.ai = Mock()
        orchestrator.agent.understand.return_value = {
            "intent": "unknown"
        }
        orchestrator.ai.answer.return_value = "Mock AI response"

        result = orchestrator.prepare_request(
            "Explain artificial intelligence"
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["route"], "conversation")
        self.assertEqual(result["message"], "Mock AI response")
        orchestrator.agent.execute.assert_not_called()

    def test_verified_success(self):
        result = self.orchestrator._normalize_action_result({
            "status": "success",
            "verified": True,
        })

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["route"], "action")

    def test_blocked_action(self):
        result = self.orchestrator._normalize_action_result({
            "status": "blocked",
            "reason": "Permission denied",
        })

        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["message"], "Permission denied")

    def test_waiting_for_approval(self):
        result = self.orchestrator._normalize_action_result({
            "status": "waiting_for_approval",
            "reason": "Approval required",
        })

        self.assertEqual(
            result["status"],
            "waiting_for_approval",
        )

    def test_execution_failure(self):
        result = self.orchestrator._normalize_action_result({
            "status": "error",
            "message": "Mock execution failed",
        })

        self.assertEqual(result["status"], "error")
        self.assertEqual(
            result["message"],
            "Mock execution failed",
        )

    def test_unverified_success_is_not_success(self):
        result = self.orchestrator._normalize_action_result({
            "status": "success",
            "verified": False,
        })

        self.assertEqual(result["status"], "error")

    def test_empty_execution_results(self):
        result = self.orchestrator._normalize_action_result([])

        self.assertEqual(result["status"], "error")
        self.assertIn("no execution results", result["message"])

    def test_prepare_request_routes_self_development_instructions_as_jarvis_system(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock
        from orchestrator.self_development_engine import SelfDevelopmentEngine

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app_mod.py").write_text("A = 1\n", encoding="utf-8")

            orchestrator = JarvisOrchestrator.__new__(JarvisOrchestrator)
            orchestrator.agent = Mock()
            orchestrator.ai = Mock()
            orchestrator.self_development_engine = SelfDevelopmentEngine(project_root=root)

            res = orchestrator.prepare_request(
                "Start self development update on app_mod.py"
            )
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["route"], "self_development")
            self.assertTrue(res["data"]["auto_started"])
            self.assertIn("app_mod.py", res["data"]["matched_targets"])
            self.assertIn("app_mod.py", res["data"]["plan"]["impact_analysis"])
            orchestrator.agent.execute.assert_not_called()

            blocked = orchestrator.prepare_request(
                "Self development update for ai_core/starv_llm_v2.pt"
            )
            self.assertEqual(blocked["status"], "blocked")
            self.assertEqual(blocked["route"], "self_development")


if __name__ == "__main__":
    unittest.main()
