import unittest
from unittest.mock import Mock

from agent.agent import PersonalAIAgent
from security.authorization_policy import AuthorizationPolicy


class FakeSecurityManager:
    def __init__(self, settings):
        self.settings = settings

    def is_enabled(self, name):
        return self.settings.get(name, False)


class FakePermissionManager:
    def __init__(self, permissions):
        self.permissions = permissions

    def is_allowed(self, name):
        return self.permissions.get(name, False)


class AuthorizationIntegrationTests(unittest.TestCase):

    def make_agent(self, security_settings=None, permissions=None):
        agent = PersonalAIAgent.__new__(PersonalAIAgent)

        security = FakeSecurityManager(
            security_settings or {}
        )
        permission_manager = FakePermissionManager(
            permissions or {}
        )

        agent.authorization_policy = AuthorizationPolicy(
            security,
            permission_manager,
        )

        agent.build_approval = Mock()
        agent.computer = Mock()
        agent.executor = Mock()
        agent.files = Mock()
        agent.project_builder = Mock()
        agent.task_runner = Mock()
        agent.verifier = Mock()

        agent.verifier.verify.return_value = {
            "verified": True,
            "reason": "Mock verification passed",
        }

        return agent

    def test_blocked_type_text_does_not_execute(self):
        agent = self.make_agent(
            security_settings={"computer_control": False},
            permissions={
                "Computer Control": True,
                "Type Text": True,
            },
        )

        result = agent.execute([
            {
                "action": "type_text",
                "text": "This must not be typed",
            }
        ])

        self.assertEqual(result[0]["status"], "blocked")
        agent.computer.type_text.assert_not_called()
        agent.verifier.verify.assert_not_called()

    def test_authorized_type_text_executes_and_verifies(self):
        agent = self.make_agent(
            security_settings={"computer_control": True},
            permissions={
                "Computer Control": True,
                "Type Text": True,
            },
        )

        result = agent.execute([
            {
                "action": "type_text",
                "text": "Mock test text",
            }
        ])

        agent.computer.type_text.assert_called_once_with(
            "Mock test text"
        )
        agent.verifier.verify.assert_called_once()

        self.assertEqual(result[0]["status"], "success")
        self.assertTrue(result[0]["verified"])

    def test_project_creation_waits_for_approval(self):
        agent = self.make_agent(
            security_settings={"file_access": True},
            permissions={"Create Projects": True},
        )
        agent.build_approval.can_build.return_value = False
        agent.build_approval.get_status.return_value = (
            "WAITING_FOR_APPROVAL"
        )

        result = agent.execute([
            {
                "action": "create_project",
                "name": "MockProject",
                "type": "python",
            }
        ])

        self.assertEqual(
            result[0]["status"],
            "waiting_for_approval",
        )
        agent.project_builder.create_project.assert_not_called()
        agent.verifier.verify.assert_not_called()

    def test_wait_executes_and_verifies(self):
        agent = self.make_agent()

        result = agent.execute([
            {
                "action": "wait",
                "seconds": 1,
            }
        ])

        agent.computer.wait.assert_called_once_with(1)
        agent.verifier.verify.assert_called_once()

        self.assertEqual(result[0]["status"], "success")
        self.assertTrue(result[0]["verified"])


if __name__ == "__main__":
    unittest.main()
