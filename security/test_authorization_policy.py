import unittest

from security.authorization_policy import AuthorizationPolicy


class FakeSecurityManager:
    def __init__(self, settings):
        self.settings = dict(settings)

    def is_enabled(self, permission):
        return self.settings.get(permission, False)


class FakePermissionManager:
    def __init__(self, permissions):
        self.permissions = dict(permissions)

    def is_allowed(self, permission):
        return self.permissions.get(permission, False)


class AuthorizationPolicyTests(unittest.TestCase):

    def setUp(self):
        self.security = FakeSecurityManager({
            "computer_control": True,
            "file_access": True,
            "code_execution": True,
            "external_application_access": True,
        })

        self.permissions = FakePermissionManager({
            "Computer Control": True,
            "Type Text": True,
            "Press Key": True,
            "Create Projects": True,
            "Create Folders": True,
            "Create Files": True,
            "Write Files": True,
            "Read Files": True,
            "Code Execution": True,
            "Chrome": True,
        })

        self.policy = AuthorizationPolicy(
            self.security,
            self.permissions,
        )

    def test_allowed_file_creation(self):
        result = self.policy.authorize_step({
            "action": "create_file",
            "path": "example.txt",
        })
        self.assertTrue(result["allowed"])

    def test_security_disabled_blocks_action(self):
        self.security.settings["file_access"] = False

        result = self.policy.authorize_step({
            "action": "create_file",
            "path": "example.txt",
        })

        self.assertFalse(result["allowed"])
        self.assertEqual(result["status"], "blocked")

    def test_granular_permission_disabled_blocks_action(self):
        self.permissions.permissions["Write Files"] = False

        result = self.policy.authorize_step({
            "action": "write_file",
            "path": "example.txt",
            "content": "test",
        })

        self.assertFalse(result["allowed"])

    def test_press_key_requires_both_permissions(self):
        self.permissions.permissions["Press Key"] = False

        result = self.policy.authorize_step({
            "action": "press_key",
            "key": "enter",
        })

        self.assertFalse(result["allowed"])

    def test_type_text_requires_computer_control(self):
        self.permissions.permissions["Computer Control"] = False

        result = self.policy.authorize_step({
            "action": "type_text",
            "text": "hello",
        })

        self.assertFalse(result["allowed"])

    def test_application_requires_application_permission(self):
        result = self.policy.authorize_step({
            "action": "open_application",
            "application": "UnknownApp",
        })

        self.assertFalse(result["allowed"])

    def test_application_requires_valid_name(self):
        result = self.policy.authorize_step({
            "action": "open_application",
            "application": "",
        })

        self.assertFalse(result["allowed"])

    def test_unknown_action_is_denied(self):
        result = self.policy.authorize_step({
            "action": "delete_everything",
        })

        self.assertFalse(result["allowed"])

    def test_wait_does_not_require_external_permission(self):
        result = self.policy.authorize_step({
            "action": "wait",
            "seconds": 1,
        })

        self.assertTrue(result["allowed"])

    def test_invalid_step_is_denied(self):
        result = self.policy.authorize_step("invalid")

        self.assertFalse(result["allowed"])

    def test_empty_plan_is_denied(self):
        result = self.policy.authorize_plan([])

        self.assertFalse(result["allowed"])

    def test_plan_stops_at_first_denied_action(self):
        result = self.policy.authorize_plan([
            {"action": "read_file", "path": "example.txt"},
            {"action": "unknown_action"},
            {"action": "wait"},
        ])

        self.assertFalse(result["allowed"])
        self.assertEqual(len(result["checked_steps"]), 2)

    def test_authorized_plan(self):
        result = self.policy.authorize_plan([
            {"action": "read_file", "path": "example.txt"},
            {"action": "wait", "seconds": 1},
        ])

        self.assertTrue(result["allowed"])
        self.assertEqual(result["status"], "authorized")


if __name__ == "__main__":
    unittest.main(verbosity=2)
