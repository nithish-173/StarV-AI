import unittest

from orchestrator.agent_registry import (
    AGENT_DEFINITIONS,
    validate_agent_id,
    get_agent_definition,
    is_agent_available,
    authorize_agent_plan,
)


class AgentRegistryTests(unittest.TestCase):

    def test_all_seven_agents_are_registered(self):
        self.assertEqual(len(AGENT_DEFINITIONS), 7)

    def test_unknown_agent_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_agent_id("unknown_agent")

    def test_main_chat_retains_legacy_action_routing(self):
        result = authorize_agent_plan(
            "main_chat",
            [{"action": "open_application"}],
        )
        self.assertTrue(result["allowed"])

    def test_coding_agent_allows_file_creation(self):
        result = authorize_agent_plan(
            "coding_agent",
            [{"action": "create_file"}],
        )
        self.assertTrue(result["allowed"])

    def test_coding_agent_rejects_system_control(self):
        result = authorize_agent_plan(
            "coding_agent",
            [{"action": "open_application"}],
        )
        self.assertFalse(result["allowed"])

    def test_system_agent_allows_application_control(self):
        result = authorize_agent_plan(
            "system_agent",
            [{"action": "open_application"}],
        )
        self.assertTrue(result["allowed"])

    def test_system_agent_rejects_file_creation(self):
        result = authorize_agent_plan(
            "system_agent",
            [{"action": "create_file"}],
        )
        self.assertFalse(result["allowed"])

    def test_browser_agent_is_unavailable(self):
        self.assertFalse(is_agent_available("browser_agent"))

        result = authorize_agent_plan(
            "browser_agent",
            [{"action": "open_application"}],
        )
        self.assertFalse(result["allowed"])

    def test_research_agent_cannot_prepare_action_plans(self):
        result = authorize_agent_plan(
            "research_agent",
            [{"action": "read_file"}],
        )
        self.assertFalse(result["allowed"])

    def test_memory_agent_cannot_prepare_action_plans(self):
        result = authorize_agent_plan(
            "memory_agent",
            [{"action": "write_file"}],
        )
        self.assertFalse(result["allowed"])

    def test_task_agent_cannot_execute_action_plans(self):
        result = authorize_agent_plan(
            "task_agent",
            [{"action": "run_python"}],
        )
        self.assertFalse(result["allowed"])

    def test_empty_plan_is_rejected(self):
        result = authorize_agent_plan("coding_agent", [])
        self.assertFalse(result["allowed"])


if __name__ == "__main__":
    unittest.main()
