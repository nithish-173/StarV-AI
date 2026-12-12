import unittest
from unittest.mock import ANY, Mock

from orchestrator.jarvis_orchestrator import JarvisOrchestrator
from agent.manager import Manager
import tempfile
from agent.checkpoint_manager import CheckpointManager


class AgentCapabilityIntegrationTests(unittest.TestCase):

    def setUp(self):
        self.orchestrator = JarvisOrchestrator.__new__(
            JarvisOrchestrator
        )
        self.orchestrator.agent = Mock()
        self.orchestrator.ai = Mock()

    def test_coding_agent_can_prepare_file_action(self):
        plan = [{"step": 1, "action": "create_file", "path": "test.py"}]
        self.orchestrator.agent.understand.return_value = {
            "intent": "create_file"
        }
        self.orchestrator.agent.plan.return_value = plan

        result = self.orchestrator.prepare_request(
            "Create file test.py",
            agent_id="coding_agent",
        )

        self.assertEqual(result["status"], "pending_approval")
        self.assertEqual(result["data"]["agent_id"], "coding_agent")
        self.assertEqual(result["data"]["plan"], plan)
        self.orchestrator.agent.execute.assert_not_called()

    def test_coding_agent_cannot_prepare_system_action(self):
        self.orchestrator.agent.understand.return_value = {
            "intent": "open_application"
        }
        self.orchestrator.agent.plan.return_value = [
            {"step": 1, "action": "open_application",
             "application": "notepad"}
        ]

        result = self.orchestrator.prepare_request(
            "Open notepad",
            agent_id="coding_agent",
        )

        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["route"], "agent_capability")
        self.orchestrator.agent.execute.assert_not_called()

    def test_system_agent_cannot_prepare_file_action(self):
        self.orchestrator.agent.understand.return_value = {
            "intent": "create_file"
        }
        self.orchestrator.agent.plan.return_value = [
            {"step": 1, "action": "create_file", "path": "test.py"}
        ]

        result = self.orchestrator.prepare_request(
            "Create file test.py",
            agent_id="system_agent",
        )

        self.assertEqual(result["status"], "blocked")
        self.orchestrator.agent.execute.assert_not_called()

    def test_browser_agent_is_blocked_before_understanding(self):
        result = self.orchestrator.prepare_request(
            "Open a website",
            agent_id="browser_agent",
        )

        self.assertEqual(result["status"], "blocked")
        self.orchestrator.agent.understand.assert_not_called()

    def test_unknown_agent_is_rejected(self):
        result = self.orchestrator.prepare_request(
            "Hello",
            agent_id="unknown_agent",
        )

        self.assertEqual(result["status"], "error")
        self.orchestrator.agent.understand.assert_not_called()

    def test_main_chat_default_conversation_routing_is_preserved(self):
        self.orchestrator.agent.understand.return_value = {
            "intent": "unknown"
        }
        self.orchestrator.ai.answer.return_value = "Existing response"

        result = self.orchestrator.prepare_request("Explain AI")

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["route"], "conversation")
        self.assertEqual(result["message"], "Existing response")

    def test_direct_execution_rejects_disallowed_agent_action(self):
        self.orchestrator.agent.understand.return_value = {
            "intent": "open_application"
        }
        self.orchestrator.agent.plan.return_value = [
            {"step": 1, "action": "open_application",
             "application": "notepad"}
        ]

        result = self.orchestrator.handle_request(
            "Open notepad",
            agent_id="coding_agent",
        )

        self.assertEqual(result["status"], "blocked")
        self.orchestrator.agent.execute.assert_not_called()


    def test_valid_owner_id_is_forwarded_to_manager(self):
        plan = [{"step": 1, "action": "create_file", "path": "test.py"}]
        self.orchestrator.agent.understand.return_value = {
            "intent": "create_file"
        }
        self.orchestrator.agent.plan.return_value = plan

        manager_result = Mock()
        manager_result.status = "SUCCESS"
        manager_result.execution_result = {
            "status": "success",
            "verified": True,
        }

        self.orchestrator.manager = Mock()
        self.orchestrator.manager.run_prepared_plan.return_value = (
            manager_result
        )

        result = self.orchestrator.handle_request(
            "Create file test.py",
            agent_id="coding_agent",
            owner_id=101,
        )

        self.assertEqual(result["status"], "success")
        self.orchestrator.manager.run_prepared_plan.assert_called_once_with(
            "Create file test.py",
            plan,
            task_id=ANY,
            owner_id=101,
            agent_id="coding_agent",
            execution_context={"user_id": 101},
            require_existing_checkpoint=False,
        )

    def test_action_without_owner_id_is_blocked(self):
        plan = [{"step": 1, "action": "create_file", "path": "test.py"}]
        self.orchestrator.agent.understand.return_value = {
            "intent": "create_file"
        }
        self.orchestrator.agent.plan.return_value = plan
        self.orchestrator.manager = Mock()

        result = self.orchestrator.handle_request(
            "Create file test.py",
            agent_id="coding_agent",
        )

        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["route"], "identity")
        self.orchestrator.manager.run_prepared_plan.assert_not_called()

    def test_invalid_owner_ids_are_rejected_before_understanding(self):
        invalid_ids = [0, -1, "101", True, False, 1.5]
        self.orchestrator.manager = Mock()

        for owner_id in invalid_ids:
            with self.subTest(owner_id=owner_id):
                result = self.orchestrator.handle_request(
                    "Create file test.py",
                    agent_id="coding_agent",
                    owner_id=owner_id,
                )
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["route"], "identity")

        self.orchestrator.agent.understand.assert_not_called()
        self.orchestrator.manager.run_prepared_plan.assert_not_called()

    def test_manager_forwards_user_id_to_normal_executor(self):
        from agent.manager import Manager

        plan = [{"step": 1, "action": "create_file", "path": "test.py"}]
        executor = Mock(return_value={
            "status": "success",
            "verified": True,
        })
        verifier = Mock(return_value={
            "status": "VERIFIED",
            "verified": True,
        })

        manager = Manager(
            executor=executor,
            verifier=verifier,
            max_attempts=1,
        )

        result = manager.run_prepared_plan(
            "Create file test.py",
            plan,
            owner_id=101,
            agent_id="coding_agent",
            execution_context={"user_id": 101},
        )

        self.assertEqual(result.status, "SUCCESS")
        executor.assert_called_once_with(plan, user_id=101)



    def test_checkpoint_rejects_invalid_stored_owner_ids(self):
        with tempfile.TemporaryDirectory(
            prefix="pa_owner_validation_"
        ) as temp_dir:
            manager = CheckpointManager(temp_dir)

            checkpoint = manager.save(
                "owner_validation_test",
                "Checkpoint owner validation",
                "EXECUTING",
                create_only=True,
                owner_id=1,
                agent_id="coding_agent",
            )

            valid, reason = manager.validate_checkpoint(
                checkpoint,
                expected_task_id="owner_validation_test",
                owner_id=1,
                agent_id="coding_agent",
            )
            self.assertTrue(valid, reason)

            invalid_owner_ids = [True, False, '1', 0, -1, 1.0]

            for invalid_owner_id in invalid_owner_ids:
                with self.subTest(owner_id=repr(invalid_owner_id)):
                    tampered = dict(checkpoint)
                    tampered["owner_id"] = invalid_owner_id

                    valid, reason = manager.validate_checkpoint(
                        tampered,
                        expected_task_id="owner_validation_test",
                        owner_id=1,
                        agent_id="coding_agent",
                    )

                    self.assertFalse(valid)
                    self.assertEqual(
                        reason,
                        "Checkpoint owner_id is invalid.",
                    )

if __name__ == "__main__":
    unittest.main()

