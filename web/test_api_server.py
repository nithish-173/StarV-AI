import gc
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from agent.checkpoint_manager import CheckpointManager
from agent.memory_integration import MemoryIntegration
from eco_ai import history_store
from web import conversation_store, task_approval_store, user_store

_IMPORT_DB_TEMPDIR = None
if "web.api_server" not in sys.modules:
    _IMPORT_DB_TEMPDIR = tempfile.TemporaryDirectory(
        prefix="personal_ai_api_import_db_"
    )
    _import_db_path = Path(_IMPORT_DB_TEMPDIR.name) / "import_api_tests.db"
    _saved_import_db_paths = (
        user_store.DATABASE_PATH,
        conversation_store.DATABASE_PATH,
        history_store.DATABASE_PATH,
    )
    user_store.DATABASE_PATH = _import_db_path
    conversation_store.DATABASE_PATH = _import_db_path
    history_store.DATABASE_PATH = _import_db_path
    try:
        from web import api_server
    finally:
        (
            user_store.DATABASE_PATH,
            conversation_store.DATABASE_PATH,
            history_store.DATABASE_PATH,
        ) = _saved_import_db_paths
else:
    from web import api_server


def tearDownModule():
    global _IMPORT_DB_TEMPDIR
    if _IMPORT_DB_TEMPDIR is not None:
        _IMPORT_DB_TEMPDIR.cleanup()
        _IMPORT_DB_TEMPDIR = None


def _make_journal_execute_side_effect(
    raw_result,
    *,
    terminal_status="VERIFIED",
    emit_journal=True,
    step_id="1",
):
    """Simulate M3C Agent execution callbacks for mocked agent.execute tests."""

    def _side_effect(
        plan,
        resume_state=None,
        checkpoint_callback=None,
        action_journal_callback=None,
        **kwargs,
    ):
        if emit_journal and callable(action_journal_callback):
            action = (
                plan[0].get("action", "unknown")
                if isinstance(plan, list)
                and plan
                and isinstance(plan[0], dict)
                else "unknown"
            )
            if terminal_status == "BLOCKED":
                action_journal_callback(
                    step_id,
                    action,
                    "BLOCKED",
                    {"reason": "Execution blocked."},
                )
            else:
                action_journal_callback(step_id, action, "IN_PROGRESS", {})
                action_journal_callback(
                    step_id,
                    action,
                    "ACTION_COMPLETED",
                    {"executor_status": "success"},
                )
                action_journal_callback(
                    step_id,
                    action,
                    terminal_status,
                    {"verified": terminal_status == "VERIFIED"},
                )

        if callable(checkpoint_callback) and isinstance(raw_result, list):
            checkpoint_callback(plan, raw_result)

        return raw_result

    return _side_effect


class PersonalAIAPITests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(api_server.app)

    def setUp(self):
        self._test_tempdir = tempfile.TemporaryDirectory(
            prefix="personal_ai_api_tests_"
        )
        temp_root = Path(self._test_tempdir.name)
        checkpoint_dir = temp_root / "checkpoints"
        memory_dir = temp_root / "memory"
        test_db_path = temp_root / "personal_ai_api_tests.db"

        self._original_checkpoint_manager = (
            api_server.jarvis_orchestrator.checkpoint_manager
        )
        self._original_manager_checkpoint_manager = (
            api_server.jarvis_orchestrator.manager.checkpoint_manager
        )
        self._original_memory_integration = (
            api_server.jarvis_orchestrator.memory_integration
        )
        self._original_manager_memory_integration = (
            api_server.jarvis_orchestrator.manager.memory_integration
        )
        self._original_db_paths = (
            user_store.DATABASE_PATH,
            conversation_store.DATABASE_PATH,
            history_store.DATABASE_PATH,
        )

        self.addCleanup(self._restore_isolation)

        isolated_checkpoint = CheckpointManager(checkpoint_dir)
        isolated_memory = MemoryIntegration(memory_dir=memory_dir)

        api_server.jarvis_orchestrator.checkpoint_manager = isolated_checkpoint
        api_server.jarvis_orchestrator.manager.checkpoint_manager = (
            isolated_checkpoint
        )
        api_server.jarvis_orchestrator.memory_integration = isolated_memory
        api_server.jarvis_orchestrator.manager.memory_integration = (
            isolated_memory
        )

        user_store.DATABASE_PATH = test_db_path
        conversation_store.DATABASE_PATH = test_db_path
        history_store.DATABASE_PATH = test_db_path

        user_store.init_db()
        history_store.init_db()
        conversation_store.init_db()
        task_approval_store.init_db()

    def _restore_isolation(self):
        try:
            api_server.jarvis_orchestrator.checkpoint_manager = (
                self._original_checkpoint_manager
            )
            api_server.jarvis_orchestrator.manager.checkpoint_manager = (
                self._original_manager_checkpoint_manager
            )
            api_server.jarvis_orchestrator.memory_integration = (
                self._original_memory_integration
            )
            api_server.jarvis_orchestrator.manager.memory_integration = (
                self._original_manager_memory_integration
            )
            (
                user_store.DATABASE_PATH,
                conversation_store.DATABASE_PATH,
                history_store.DATABASE_PATH,
            ) = self._original_db_paths
        finally:
            gc.collect()
            self._test_tempdir.cleanup()

    def tearDown(self):
        # Restoration and cleanup run via addCleanup(_restore_isolation).
        pass

    def test_health_endpoint(self):
        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_chat_uses_personal_ai(self):
        with patch.object(
            api_server.personal_ai,
            "answer",
            return_value="Mock chat response",
        ) as mock_answer:

            response = self.client.post(
                "/api/chat",
                json={
                    "message": "Hello",
                    "history": [],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "Mock chat response")
        mock_answer.assert_called_once()

    def test_execute_requires_authenticated_session(self):
        response = self.client.post(
            "/api/execute",
            json={
                "message": "Explain this topic",
                "history": [],
            },
        )

        self.assertEqual(response.status_code, 401)

    def test_execute_uses_orchestrator(self):
        expected = {
            "status": "success",
            "route": "conversation",
            "message": "Mock conversation response",
            "data": None,
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server.jarvis_orchestrator,
            "prepare_request",
            return_value=expected,
        ) as mock_execute:

            response = self.client.post(
                "/api/execute",
                json={
                    "message": "Mock task",
                    "history": [],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)
        mock_execute.assert_called_once()

    def test_execute_passes_conversation_history(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server.jarvis_orchestrator,
            "prepare_request",
            return_value={
                "status": "success",
                "route": "conversation",
                "message": "Mock response",
                "data": None,
            },
        ) as mock_execute:

            response = self.client.post(
                "/api/execute",
                json={
                    "message": "Follow-up task",
                    "history": [
                        {"role": "user", "content": "Previous question"},
                        {"role": "assistant", "content": "Previous answer"},
                    ],
                },
            )

        self.assertEqual(response.status_code, 200)

        kwargs = mock_execute.call_args.kwargs
        self.assertEqual(len(kwargs["recent_history"]), 2)
        self.assertEqual(
            kwargs["recent_history"][0]["content"],
            "Previous question",
        )
        self.assertIsNotNone(kwargs["conversation_context"])
        self.assertEqual(kwargs["owner_id"], 7)

    def test_blank_execute_request_is_rejected(self):
        response = self.client.post(
            "/api/execute",
            json={
                "message": "   ",
                "history": [],
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_personal_ai_agent_is_reused(self):
        self.assertIs(
            api_server.jarvis_orchestrator.ai,
            api_server.personal_ai,
        )
        self.assertIs(
            api_server.jarvis_orchestrator.agent,
            api_server.personal_ai.agent,
        )


    def test_get_approval_requires_authenticated_session(self):
        response = self.client.get("/api/approvals/test-id")
        self.assertEqual(response.status_code, 401)

    def test_approval_is_hidden_from_other_users(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=8,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=None,
        ):
            response = self.client.get("/api/approvals/test-id")

        self.assertEqual(response.status_code, 404)

    def test_approve_task_approval(self):
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "task_description": "Create a file",
            "execution_plan": [{"action": "create_file"}],
            "status": "pending",
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server,
            "transition_task_approval",
            return_value=True,
        ) as mock_transition:

            response = self.client.post(
                "/api/approvals/test-id/approve"
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "approved")
        mock_transition.assert_called_once_with(
            7, "test-id", "pending", "approved"
        )

    def test_reject_task_approval(self):
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "status": "pending",
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server,
            "transition_task_approval",
            return_value=True,
        ) as mock_transition:

            response = self.client.post(
                "/api/approvals/test-id/reject",
                json={"feedback": "Not required"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "rejected")
        mock_transition.assert_called_once_with(
            7, "test-id", "pending", "rejected", "Not required"
        )

    def test_request_changes_for_task_approval(self):
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "status": "pending",
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server,
            "transition_task_approval",
            return_value=True,
        ) as mock_transition:

            response = self.client.post(
                "/api/approvals/test-id/request-changes",
                json={"feedback": "Change the filename"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "changes_requested")
        mock_transition.assert_called_once_with(
            7, "test-id", "pending", "changes_requested",
            "Change the filename"
        )

    def test_approval_cannot_be_transitioned_twice(self):
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "status": "approved",
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server,
            "transition_task_approval",
            return_value=False,
        ):
            response = self.client.post(
                "/api/approvals/test-id/approve"
            )

        self.assertEqual(response.status_code, 409)


    def test_execute_action_creates_pending_approval_without_execution(self):
        plan = [
            {
                "action": "create_file",
                "path": "example.txt",
                "content": "Mock content",
            }
        ]

        prepared_result = {
            "status": "pending_approval",
            "route": "action",
            "message": "Plan ready",
            "data": {
                "intent": "create_file",
                "plan": plan,
            },
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server.jarvis_orchestrator,
            "prepare_request",
            return_value=prepared_result,
        ) as mock_prepare, patch.object(
            api_server,
            "create_task_approval",
            return_value="mock-approval-id",
        ) as mock_create, patch.object(
            api_server.jarvis_orchestrator.agent,
            "execute",
        ) as mock_execute:

            response = self.client.post(
                "/api/execute",
                json={
                    "message": "Create example.txt",
                    "history": [],
                },
            )

        self.assertEqual(response.status_code, 200)

        body = response.json()

        self.assertEqual(body["status"], "pending_approval")
        self.assertEqual(body["route"], "action")
        self.assertEqual(
            body["data"]["approval_id"],
            "mock-approval-id",
        )
        self.assertEqual(
            body["data"]["approval_status"],
            "pending",
        )
        self.assertEqual(body["data"]["plan"], plan)

        mock_prepare.assert_called_once()
        mock_create.assert_called_once_with(
            7,
            "Create example.txt",
            plan,
            agent_id="main_chat",
            conversation_id=None,
        )
        mock_execute.assert_not_called()


    def test_execute_persists_agent_conversation_metadata(self):
        plan = [
            {
                "action": "create_file",
                "path": "coding.py",
                "content": "print('hello')",
            }
        ]

        pending_result = {
            "status": "pending_approval",
            "route": "action",
            "message": "Waiting for approval",
            "data": {"plan": plan},
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server.jarvis_orchestrator,
            "prepare_request",
            return_value=pending_result,
        ), patch.object(
            api_server,
            "create_task_approval",
            return_value="coding-approval-123",
        ) as mock_create:

            response = self.client.post(
                "/api/execute",
                json={
                    "message": "Create coding.py",
                    "agent_id": "coding_agent",
                    "conversation_id": "coding-conversation-123",
                    "history": [],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["data"]["approval_id"],
            "coding-approval-123",
        )

        mock_create.assert_called_once_with(
            7,
            "Create coding.py",
            plan,
            agent_id="coding_agent",
            conversation_id="coding-conversation-123",
        )

    def test_execute_approved_task_requires_authentication(self):
        response = self.client.post(
            "/api/approvals/test-id/execute"
        )

        self.assertEqual(response.status_code, 401)

    def test_execute_approved_task_hides_missing_or_other_owner(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=None,
        ), patch.object(
            api_server.jarvis_orchestrator.agent,
            "execute",
        ) as mock_execute:
            response = self.client.post(
                "/api/approvals/test-id/execute"
            )

        self.assertEqual(response.status_code, 404)
        mock_execute.assert_not_called()

    def test_execute_approved_task_rejects_non_approved_status(self):
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "status": "pending",
            "execution_plan": [
                {"action": "create_file", "path": "mock.txt"}
            ],
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server.jarvis_orchestrator.agent,
            "execute",
        ) as mock_execute:
            response = self.client.post(
                "/api/approvals/test-id/execute"
            )

        self.assertEqual(response.status_code, 409)
        mock_execute.assert_not_called()

    def test_execute_project_uses_api_approval_without_legacy_build_approval(self):
        plan = [{"action": "create_project", "name": "MockProject"}]
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "status": "approved",
            "execution_plan": plan,
        }
        raw_result = [{
            "status": "success",
            "action": "create_project",
            "verified": True,
            "verification_reason": "Mock project creation verified",
        }]

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server.jarvis_orchestrator.agent,
            "can_build",
            return_value=False,
        ) as mock_can_build, patch.object(
            api_server.jarvis_orchestrator.agent,
            "get_build_status",
            return_value="WAITING_FOR_APPROVAL",
        ) as mock_get_build_status, patch.object(
            api_server.jarvis_orchestrator.agent,
            "check_permissions",
            return_value={"allowed": True},
        ), patch.object(
            api_server,
            "transition_task_approval",
            side_effect=[True, True],
        ) as mock_transition, patch.object(
            api_server.jarvis_orchestrator.agent,
            "execute",
            side_effect=_make_journal_execute_side_effect(
                raw_result,
                terminal_status="VERIFIED",
            ),
        ) as mock_execute:
            response = self.client.post(
                "/api/approvals/test-id/execute"
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "completed")
        mock_execute.assert_called_once()
        self.assertEqual(mock_execute.call_args.args, (plan,))
        self.assertTrue(
            callable(
                mock_execute.call_args.kwargs.get("progress_callback")
            )
        )
        mock_can_build.assert_not_called()
        mock_get_build_status.assert_not_called()
        self.assertEqual(
            mock_transition.call_args_list[0].args,
            (7, "test-id", "approved", "executing"),
        )
        self.assertEqual(
            mock_transition.call_args_list[1].args,
            (7, "test-id", "executing", "completed"),
        )

    def test_execute_approved_task_rejects_permission_denial(self):
        plan = [{"action": "create_file", "path": "mock.txt"}]
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "status": "approved",
            "execution_plan": plan,
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server.jarvis_orchestrator.agent,
            "check_permissions",
            return_value={"allowed": False},
        ), patch.object(
            api_server,
            "transition_task_approval",
        ) as mock_transition, patch.object(
            api_server.jarvis_orchestrator.agent,
            "execute",
        ) as mock_execute:
            response = self.client.post(
                "/api/approvals/test-id/execute"
            )

        self.assertEqual(response.status_code, 403)
        mock_transition.assert_not_called()
        mock_execute.assert_not_called()

    def test_execute_approved_task_rejects_duplicate_claim(self):
        plan = [{"action": "create_file", "path": "mock.txt"}]
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "status": "approved",
            "execution_plan": plan,
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server.jarvis_orchestrator.agent,
            "check_permissions",
            return_value={"allowed": True},
        ), patch.object(
            api_server,
            "transition_task_approval",
            return_value=False,
        ) as mock_transition, patch.object(
            api_server.jarvis_orchestrator.agent,
            "execute",
        ) as mock_execute:
            response = self.client.post(
                "/api/approvals/test-id/execute"
            )

        self.assertEqual(response.status_code, 409)
        mock_transition.assert_called_once_with(
            7, "test-id", "approved", "executing"
        )
        mock_execute.assert_not_called()

    def test_android_approved_plan_passes_authenticated_context(self):
        plan = [{
            "action": "open_android_application",
            "application": "whatsapp",
            "device_slot": 1,
        }]
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "status": "approved",
            "execution_plan": plan,
        }
        raw_result = [{
            "status": "success",
            "action": "open_android_application",
            "verified": True,
        }]

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server.jarvis_orchestrator.agent,
            "check_permissions",
            return_value={"allowed": True},
        ), patch.object(
            api_server,
            "transition_task_approval",
            side_effect=[True, True],
        ), patch.object(
            api_server,
            "get_android_device_manager",
        ) as mock_manager_factory, patch.object(
            api_server.jarvis_orchestrator.agent,
            "execute",
            side_effect=_make_journal_execute_side_effect(
                raw_result,
                terminal_status="VERIFIED",
            ),
        ) as mock_execute:

            response = self.client.post(
                "/api/approvals/test-id/execute"
            )

        self.assertEqual(response.status_code, 200)
        mock_manager_factory.assert_called_once()

        mock_execute.assert_called_once()
        self.assertEqual(mock_execute.call_args.args, (plan,))
        self.assertEqual(mock_execute.call_args.kwargs["user_id"], 7)
        self.assertIs(mock_execute.call_args.kwargs["android_device_manager"], mock_manager_factory.return_value)
        self.assertTrue(callable(mock_execute.call_args.kwargs.get("progress_callback")))

    def test_non_android_approved_plan_does_not_initialize_android_manager(self):
        plan = [{"action": "create_file", "path": "mock.txt"}]
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "status": "approved",
            "execution_plan": plan,
        }
        raw_result = [{
            "status": "success",
            "action": "create_file",
            "verified": True,
        }]

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server.jarvis_orchestrator.agent,
            "check_permissions",
            return_value={"allowed": True},
        ), patch.object(
            api_server,
            "transition_task_approval",
            side_effect=[True, True],
        ), patch.object(
            api_server,
            "get_android_device_manager",
        ) as mock_manager_factory, patch.object(
            api_server.jarvis_orchestrator.agent,
            "execute",
            side_effect=_make_journal_execute_side_effect(
                raw_result,
                terminal_status="VERIFIED",
            ),
        ) as mock_execute:

            response = self.client.post(
                "/api/approvals/test-id/execute"
            )

        self.assertEqual(response.status_code, 200)
        mock_manager_factory.assert_not_called()
        mock_execute.assert_called_once()
        self.assertEqual(mock_execute.call_args.args, (plan,))
        self.assertTrue(callable(mock_execute.call_args.kwargs.get("progress_callback")))
    def test_approved_task_executes_exact_stored_plan(self):
        plan = [{"action": "create_file", "path": "mock.txt"}]
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "status": "approved",
            "execution_plan": plan,
        }
        raw_result = [{
            "status": "success",
            "action": "create_file",
            "verified": True,
            "verification_reason": "Mock verification passed",
        }]

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server.jarvis_orchestrator.agent,
            "check_permissions",
            return_value={"allowed": True},
        ), patch.object(
            api_server,
            "transition_task_approval",
            side_effect=[True, True],
        ) as mock_transition, patch.object(
            api_server.jarvis_orchestrator.agent,
            "execute",
            side_effect=_make_journal_execute_side_effect(
                raw_result,
                terminal_status="VERIFIED",
            ),
        ) as mock_execute:
            response = self.client.post(
                "/api/approvals/test-id/execute"
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "completed")
        mock_execute.assert_called_once()
        self.assertEqual(mock_execute.call_args.args, (plan,))
        self.assertTrue(callable(mock_execute.call_args.kwargs.get("progress_callback")))
        self.assertEqual(mock_transition.call_args_list[0].args, (
            7, "test-id", "approved", "executing"
        ))
        self.assertEqual(mock_transition.call_args_list[1].args, (
            7, "test-id", "executing", "completed"
        ))

    def test_approved_task_marks_unverified_execution_failed(self):
        plan = [{"action": "create_file", "path": "mock.txt"}]
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "status": "approved",
            "execution_plan": plan,
        }
        raw_result = [{
            "status": "success",
            "action": "create_file",
            "verified": False,
            "verification_reason": "Mock verification failed",
        }]

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server.jarvis_orchestrator.agent,
            "check_permissions",
            return_value={"allowed": True},
        ), patch.object(
            api_server,
            "transition_task_approval",
            side_effect=[True, True],
        ) as mock_transition, patch.object(
            api_server.jarvis_orchestrator.agent,
            "execute",
            side_effect=_make_journal_execute_side_effect(
                raw_result,
                terminal_status="FAILED",
            ),
        ):
            response = self.client.post(
                "/api/approvals/test-id/execute"
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "failed")
        self.assertEqual(mock_transition.call_args_list[1].args, (
            7, "test-id", "executing", "failed"
        ))

    def test_execution_waiting_for_approval_marks_claim_failed(self):
        plan = [{"action": "create_project", "name": "MockProject"}]
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "status": "approved",
            "execution_plan": plan,
        }
        raw_result = [{
            "status": "waiting_for_approval",
            "reason": "Execution returned a waiting-for-approval result",
        }]

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server.jarvis_orchestrator.agent,
            "check_permissions",
            return_value={"allowed": True},
        ), patch.object(
            api_server,
            "transition_task_approval",
            side_effect=[True, True],
        ) as mock_transition, patch.object(
            api_server.jarvis_orchestrator.agent,
            "execute",
            side_effect=_make_journal_execute_side_effect(
                raw_result,
                emit_journal=False,
            ),
        ) as mock_execute:
            response = self.client.post(
                "/api/approvals/test-id/execute"
            )

        body = response.json()
        self.assertEqual(response.status_code, 409)
        self.assertEqual(body["status"], "failed")
        self.assertEqual(body["result"]["status"], "reconciliation_required")
        self.assertIs(body["result"]["data"]["reconciliation_required"], True)
        self.assertEqual(body["execution"]["manager_status"], "UNCONFIRMED")
        mock_execute.assert_called_once()
        self.assertEqual(mock_execute.call_args.args, (plan,))
        self.assertTrue(
            callable(
                mock_execute.call_args.kwargs.get("progress_callback")
            )
        )
        self.assertEqual(
            mock_transition.call_args_list[0].args,
            (7, "test-id", "approved", "executing"),
        )
        self.assertEqual(
            mock_transition.call_args_list[1].args,
            (7, "test-id", "executing", "failed"),
        )

    def test_checkpoint_memory_and_databases_are_isolated_to_temp_dir(self):
        temp_root = Path(self._test_tempdir.name).resolve()

        self.assertEqual(
            api_server.jarvis_orchestrator.checkpoint_manager.checkpoint_dir.resolve(),
            (temp_root / "checkpoints").resolve(),
        )
        self.assertEqual(
            api_server.jarvis_orchestrator.manager.checkpoint_manager.checkpoint_dir.resolve(),
            (temp_root / "checkpoints").resolve(),
        )
        self.assertEqual(
            api_server.jarvis_orchestrator.memory_integration.memory.memory_dir.resolve(),
            (temp_root / "memory").resolve(),
        )
        self.assertEqual(
            api_server.jarvis_orchestrator.manager.memory_integration.memory.memory_dir.resolve(),
            (temp_root / "memory").resolve(),
        )
        self.assertEqual(
            user_store.DATABASE_PATH.resolve(),
            (temp_root / "personal_ai_api_tests.db").resolve(),
        )
        self.assertEqual(
            conversation_store.DATABASE_PATH.resolve(),
            (temp_root / "personal_ai_api_tests.db").resolve(),
        )
        self.assertEqual(
            history_store.DATABASE_PATH.resolve(),
            (temp_root / "personal_ai_api_tests.db").resolve(),
        )

    def test_approved_execution_persists_only_inside_temp_storage(self):
        temp_root = Path(self._test_tempdir.name).resolve()
        plan = [{"action": "create_file", "path": "isolated.txt"}]
        approval = {
            "approval_id": "isolated-test-id",
            "user_id": 7,
            "status": "approved",
            "execution_plan": plan,
        }
        raw_result = [{
            "status": "success",
            "action": "create_file",
            "verified": True,
        }]

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server.jarvis_orchestrator.agent,
            "check_permissions",
            return_value={"allowed": True},
        ), patch.object(
            api_server,
            "transition_task_approval",
            side_effect=[True, True],
        ), patch.object(
            api_server.jarvis_orchestrator.agent,
            "execute",
            side_effect=_make_journal_execute_side_effect(
                raw_result,
                terminal_status="VERIFIED",
            ),
        ):
            response = self.client.post(
                "/api/approvals/isolated-test-id/execute"
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(
            list((temp_root / "checkpoints").rglob("isolated-test-id.json"))
        )
        self.assertTrue(
            (temp_root / "memory" / "multi_memory.json").is_file()
        )

    def test_http_exception_during_execution_marks_approval_failed(self):
        plan = [{"action": "create_file", "path": "mock.txt"}]
        approval = {
            "approval_id": "test-id",
            "user_id": 7,
            "status": "approved",
            "execution_plan": plan,
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_task_approval",
            return_value=approval,
        ), patch.object(
            api_server.jarvis_orchestrator.agent,
            "check_permissions",
            return_value={"allowed": True},
        ), patch.object(
            api_server,
            "transition_task_approval",
            side_effect=[True, True],
        ) as mock_transition, patch.object(
            api_server.jarvis_orchestrator.agent,
            "execute",
            side_effect=api_server.HTTPException(
                status_code=418,
                detail="Mock execution exception",
            ),
        ) as mock_execute:

            response = self.client.post(
                "/api/approvals/test-id/execute"
            )

        self.assertEqual(response.status_code, 418)
        self.assertEqual(
            response.json()["detail"],
            "Mock execution exception",
        )
        mock_execute.assert_called_once()
        self.assertEqual(mock_execute.call_args.args, (plan,))
        self.assertTrue(callable(mock_execute.call_args.kwargs.get("progress_callback")))
        self.assertEqual(
            mock_transition.call_args_list[0].args,
            (7, "test-id", "approved", "executing"),
        )
        self.assertEqual(
            mock_transition.call_args_list[1].args,
            (7, "test-id", "executing", "failed"),
        )

    def test_orchestrator_wires_sqlite_identity_verifier(self):
        verifier = self._original_memory_integration.identity_verifier
        self.assertIs(verifier, api_server._verify_registered_user_identity)
        self.assertTrue(callable(verifier))
        with patch.object(api_server, "get_user_by_id", return_value={"id": 42}) as mock_lookup:
            self.assertTrue(verifier(42, "legacy_owner_review"))
            mock_lookup.assert_called_once_with(42)
        with patch.object(api_server, "get_user_by_id", return_value=None):
            self.assertFalse(verifier(999, "legacy_owner_review"))
        self.assertFalse(verifier(True, "legacy_owner_review"))
        self.assertFalse(verifier(0, "legacy_owner_review"))


if __name__ == "__main__":
    unittest.main(verbosity=2)


