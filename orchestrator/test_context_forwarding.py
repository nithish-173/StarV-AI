import unittest
from unittest.mock import Mock

from orchestrator.jarvis_orchestrator import JarvisOrchestrator


class ContextForwardingTests(unittest.TestCase):

    def _make_orchestrator(self):
        orchestrator = JarvisOrchestrator.__new__(JarvisOrchestrator)

        agent = Mock()
        agent.understand.return_value = {"intent": "unknown"}

        ai = Mock()
        ai.answer.return_value = "Mock AI response"

        orchestrator.agent = agent
        orchestrator.ai = ai

        return orchestrator, ai

    def test_conversation_context_reaches_personal_ai(self):
        orchestrator, ai = self._make_orchestrator()

        history = [{"role": "user", "content": "Hello"}]
        context = Mock()

        result = orchestrator.handle_request(
            "Explain more",
            recent_history=history,
            conversation_context=context,
        )

        ai.answer.assert_called_once_with(
            "Explain more",
            recent_history=history,
            conversation_context=context,
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["route"], "conversation")

    def test_authorized_memory_reaches_personal_ai(self):
        orchestrator, ai = self._make_orchestrator()

        memory_integration = Mock()
        memory_integration._valid_owner_id.return_value = True

        def recall_side_effect(memory_type, query, owner_id=None, agent_id=None):
            if memory_type == "semantic":
                return [{"content": "User is developing a local Personal-AI"}]
            return []

        memory_integration.recall.side_effect = recall_side_effect
        orchestrator.memory_integration = memory_integration

        result = orchestrator.handle_request(
            "Continue my Personal-AI project",
            owner_id=101,
            agent_id="main_chat",
        )

        kwargs = ai.answer.call_args.kwargs

        self.assertEqual(
            kwargs["memory_context"],
            "[semantic] 'User is developing a local Personal-AI'",
        )
        self.assertEqual(kwargs["recent_history"], None)
        memory_integration.recall.assert_any_call(
            "semantic",
            "Continue my Personal-AI project",
            owner_id=101,
            agent_id="main_chat",
        )
        self.assertEqual(result["status"], "success")

    def test_missing_owner_does_not_recall_memory(self):
        orchestrator, ai = self._make_orchestrator()

        memory_integration = Mock()
        memory_integration._valid_owner_id.return_value = False
        orchestrator.memory_integration = memory_integration

        result = orchestrator.handle_request(
            "Continue my project",
            agent_id="main_chat",
        )

        memory_integration.recall.assert_not_called()
        self.assertNotIn("memory_context", ai.answer.call_args.kwargs)
        self.assertEqual(result["status"], "success")


    def test_prepare_request_forwards_authorized_memory(self):
        orchestrator, ai = self._make_orchestrator()

        memory_integration = Mock()
        memory_integration._valid_owner_id.return_value = True
        memory_integration.recall.side_effect = lambda memory_type, query, owner_id=None, agent_id=None: (
            [{"content": "Previous task: memory continuity"}]
            if memory_type == "episodic"
            else []
        )
        orchestrator.memory_integration = memory_integration

        result = orchestrator.prepare_request(
            "Resume the previous task",
            owner_id=101,
            agent_id="main_chat",
        )

        kwargs = ai.answer.call_args.kwargs
        self.assertEqual(
            kwargs["memory_context"],
            "[episodic] 'Previous task: memory continuity'",
        )
        self.assertEqual(result["status"], "success")
        memory_integration.recall.assert_any_call(
            "episodic",
            "Resume the previous task",
            owner_id=101,
            agent_id="main_chat",
        )


    def test_end_to_end_memory_recall_uses_isolated_storage(self):
        import tempfile
        from pathlib import Path
        from agent.memory_integration import MemoryIntegration

        orchestrator, ai = self._make_orchestrator()

        with tempfile.TemporaryDirectory(prefix="personal_ai_e2e_") as temp_dir:
            memory = MemoryIntegration(memory_dir=Path(temp_dir))
            orchestrator.memory_integration = memory

            memory.store_fact(
                "User is developing a local Personal-AI project",
                owner_id=101,
                agent_id="main_chat",
                task_id="e2e_test",
            )

            result = orchestrator.prepare_request(
                "Continue my Personal-AI project",
                owner_id=101,
                agent_id="main_chat",
            )

            self.assertEqual(result["status"], "success")
            self.assertEqual(result["route"], "conversation")

            memory_context = ai.answer.call_args.kwargs["memory_context"]
            self.assertIn(
                "User is developing a local Personal-AI project",
                memory_context,
            )

            ai.reset_mock()

            other_owner_result = orchestrator.prepare_request(
                "Continue my Personal-AI project",
                owner_id=202,
                agent_id="main_chat",
            )

            self.assertEqual(other_owner_result["status"], "success")
            self.assertNotIn(
                "memory_context",
                ai.answer.call_args.kwargs,
            )


if __name__ == "__main__":
    unittest.main()

