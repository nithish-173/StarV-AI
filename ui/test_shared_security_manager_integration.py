import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from ai_core.personal_ai import PersonalAI
from agent.agent import PersonalAIAgent
from security.security_manager import SecurityManager
from ui.personal_ai_gui import PersonalAIGUI
from ui.security_panel import SecurityPanel


class SharedSecurityManagerIntegrationTests(unittest.TestCase):

    def test_personal_ai_creates_and_injects_shared_security_manager(self):
        shared_security = object()

        with ExitStack() as stack:
            dependencies = [
                "InferenceEngine",
                "KnowledgeRetriever",
                "RelevanceEngine",
                "UnknownQuestionManager",
                "MemoryStore",
                "PermissionManager",
                "EvidenceCollector",
                "StarVAgent",
            ]

            mocks = {
                name: stack.enter_context(
                    patch(f"ai_core.personal_ai.{name}")
                )
                for name in dependencies
            }

            security_factory = stack.enter_context(
                patch(
                    "ai_core.personal_ai.SecurityManager",
                    return_value=shared_security,
                )
            )

            ai = PersonalAI()

        security_factory.assert_called_once_with()
        self.assertIs(ai.security_manager, shared_security)

        agent_call = mocks["StarVAgent"].call_args
        self.assertIs(agent_call.args[0], ai)
        self.assertIs(agent_call.args[1], ai.permissions)
        self.assertIs(
            agent_call.kwargs["security_manager"],
            shared_security,
        )

    def test_agent_uses_injected_security_manager(self):
        shared_security = object()
        permissions = object()

        with ExitStack() as stack:
            for name in (
                "CommandParser",
                "ActionVerifier",
                "ApplicationExecutor",
                "ComputerControl",
                "FileManager",
                "ProjectBuilder",
                "ProjectTypeDetector",
                "TaskRunner",
                "BuildApproval",
            ):
                stack.enter_context(patch(f"agent.agent.{name}"))

            security_factory = stack.enter_context(
                patch("agent.agent.SecurityManager")
            )

            agent = PersonalAIAgent(
                object(),
                permissions,
                security_manager=shared_security,
            )

        security_factory.assert_not_called()
        self.assertIs(agent.security_manager, shared_security)
        self.assertIs(
            agent.authorization_policy.security_manager,
            shared_security,
        )

    def test_agent_preserves_constructor_backward_compatibility(self):
        permissions = object()
        default_security = SecurityManager()

        with ExitStack() as stack:
            for name in (
                "CommandParser",
                "ActionVerifier",
                "ApplicationExecutor",
                "ComputerControl",
                "FileManager",
                "ProjectBuilder",
                "ProjectTypeDetector",
                "TaskRunner",
                "BuildApproval",
            ):
                stack.enter_context(patch(f"agent.agent.{name}"))

            stack.enter_context(
                patch(
                    "agent.agent.SecurityManager",
                    return_value=default_security,
                )
            )

            agent = PersonalAIAgent(object(), permissions)

        self.assertIs(agent.security_manager, default_security)

    def test_security_panel_uses_injected_security_manager(self):
        shared_security = object()
        parent = object()

        with patch("ui.security_panel.tk.Toplevel"), patch.object(
            SecurityPanel,
            "build_ui",
        ):
            panel = SecurityPanel(
                parent,
                security_manager=shared_security,
            )

        self.assertIs(panel.security, shared_security)

    def test_gui_passes_agent_security_manager_to_panel(self):
        shared_security = object()
        root = object()

        gui = PersonalAIGUI.__new__(PersonalAIGUI)
        gui.root = root
        gui.agent = SimpleNamespace(
            security_manager=shared_security
        )
        gui.account_open = False

        with patch("ui.security_panel.SecurityPanel") as panel_factory:
            gui.open_security_panel()

        panel_factory.assert_called_once_with(
            root,
            security_manager=shared_security,
        )


if __name__ == "__main__":
    unittest.main()

import tempfile
from pathlib import Path


class SecurityToggleAuthorizationFlowTests(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_directory.cleanup)

        self.security = SecurityManager.__new__(SecurityManager)
        self.security.security_file = (
            Path(self.temp_directory.name) / "temporary_security_settings.json"
        )
        self.security.lock_file = self.security.security_file.with_name(
            self.security.security_file.name + ".lock"
        )
        self.security.settings = self.security._load()

        self.security.enable("computer_control")

        self.permissions = {
            "Computer Control": True,
            "Type Text": True,
        }

        class TestPermissionManager:
            def __init__(self, permissions):
                self.permissions = permissions

            def is_allowed(self, name):
                return self.permissions.get(name, False)

        self.permission_manager = TestPermissionManager(
            self.permissions
        )

        self.agent = PersonalAIAgent.__new__(PersonalAIAgent)
        self.agent.security_manager = self.security
        from unittest.mock import Mock
        from security.authorization_policy import AuthorizationPolicy

        self.agent.authorization_policy = AuthorizationPolicy(
            self.security,
            self.permission_manager,
        )

        self.panel = SecurityPanel.__new__(SecurityPanel)
        self.panel.security = self.security
        self.panel.permission_rows = {
            "computer_control": {
                "button": Mock(),
                "status": Mock(),
            }
        }

        self.plan = [{
            "action": "type_text",
            "text": "Shared security toggle test",
        }]

    def test_gui_toggle_off_immediately_blocks_agent_authorization(self):
        self.assertTrue(
            self.agent.check_permissions(self.plan)["allowed"]
        )

        self.panel.toggle("computer_control")

        result = self.agent.check_permissions(self.plan)

        self.assertFalse(self.security.is_enabled("computer_control"))
        self.assertFalse(result["allowed"])
        self.assertEqual(result["status"], "blocked")

        self.panel.permission_rows["computer_control"]["button"].config.assert_called_once()
        self.panel.permission_rows["computer_control"]["status"].config.assert_called_once()

    def test_gui_toggle_on_immediately_restores_agent_authorization(self):
        self.panel.toggle("computer_control")

        blocked_result = self.agent.check_permissions(self.plan)
        self.assertFalse(blocked_result["allowed"])

        self.panel.toggle("computer_control")

        allowed_result = self.agent.check_permissions(self.plan)

        self.assertTrue(self.security.is_enabled("computer_control"))
        self.assertTrue(allowed_result["allowed"])
        self.assertEqual(allowed_result["status"], "authorized")

        self.assertEqual(
            self.panel.permission_rows["computer_control"]["button"].config.call_count,
            2,
        )
        self.assertEqual(
            self.panel.permission_rows["computer_control"]["status"].config.call_count,
            2,
        )

