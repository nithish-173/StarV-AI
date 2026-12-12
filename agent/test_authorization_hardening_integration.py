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


class AuthorizationHardeningIntegrationTests(unittest.TestCase):

    def make_agent(self, security_value=True, permission_value=True):
        agent = PersonalAIAgent.__new__(PersonalAIAgent)

        security = FakeSecurityManager({
            "computer_control": security_value,
        })

        permissions = FakePermissionManager({
            "Computer Control": permission_value,
            "Type Text": permission_value,
        })

        agent.authorization_policy = AuthorizationPolicy(
            security,
            permissions,
        )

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

    def test_string_false_security_value_prevents_execution(self):
        agent = self.make_agent(
            security_value="false",
            permission_value=True,
        )

        result = agent.execute([{
            "action": "type_text",
            "text": "This must not be typed",
        }])

        self.assertEqual(result[0]["status"], "blocked")
        agent.computer.type_text.assert_not_called()
        agent.verifier.verify.assert_not_called()

    def test_string_false_permission_value_prevents_execution(self):
        agent = self.make_agent(
            security_value=True,
            permission_value="false",
        )

        result = agent.execute([{
            "action": "type_text",
            "text": "This must not be typed",
        }])

        self.assertEqual(result[0]["status"], "blocked")
        agent.computer.type_text.assert_not_called()
        agent.verifier.verify.assert_not_called()

    def test_valid_permissions_preserve_existing_execution(self):
        agent = self.make_agent(
            security_value=True,
            permission_value=True,
        )

        result = agent.execute([{
            "action": "type_text",
            "text": "Mock integration test",
        }])

        agent.computer.type_text.assert_called_once_with(
            "Mock integration test"
        )
        agent.verifier.verify.assert_called_once()

        self.assertEqual(result[0]["status"], "success")
        self.assertTrue(result[0]["verified"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
