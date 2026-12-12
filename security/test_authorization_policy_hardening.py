import unittest

from security.authorization_policy import AuthorizationPolicy


class FakeSecurityManager:
    def __init__(self, settings=None, error=None):
        self.settings = settings or {}
        self.error = error

    def is_enabled(self, permission):
        if self.error:
            raise self.error
        return self.settings.get(permission, False)


class FakePermissionManager:
    def __init__(self, permissions=None, error=None):
        self.permissions = permissions or {}
        self.error = error

    def is_allowed(self, permission):
        if self.error:
            raise self.error
        return self.permissions.get(permission, False)


class AuthorizationPolicyHardeningTests(unittest.TestCase):

    def make_policy(self, security_value=True, permission_value=True):
        security = FakeSecurityManager({
            "file_access": security_value,
        })

        permissions = FakePermissionManager({
            "Create Files": permission_value,
        })

        return AuthorizationPolicy(security, permissions)

    def test_string_false_security_value_is_blocked(self):
        policy = self.make_policy(security_value="false")

        result = policy.authorize_step({
            "action": "create_file",
            "path": "example.txt",
        })

        self.assertFalse(result["allowed"])
        self.assertEqual(result["status"], "blocked")

    def test_integer_one_security_value_is_blocked(self):
        policy = self.make_policy(security_value=1)

        result = policy.authorize_step({
            "action": "create_file",
            "path": "example.txt",
        })

        self.assertFalse(result["allowed"])

    def test_string_false_permission_value_is_blocked(self):
        policy = self.make_policy(permission_value="false")

        result = policy.authorize_step({
            "action": "create_file",
            "path": "example.txt",
        })

        self.assertFalse(result["allowed"])

    def test_integer_one_permission_value_is_blocked(self):
        policy = self.make_policy(permission_value=1)

        result = policy.authorize_step({
            "action": "create_file",
            "path": "example.txt",
        })

        self.assertFalse(result["allowed"])

    def test_security_manager_exception_fails_closed(self):
        security = FakeSecurityManager(error=RuntimeError("security failure"))
        permissions = FakePermissionManager({"Create Files": True})
        policy = AuthorizationPolicy(security, permissions)

        result = policy.authorize_step({
            "action": "create_file",
            "path": "example.txt",
        })

        self.assertFalse(result["allowed"])
        self.assertEqual(result["status"], "blocked")

    def test_permission_manager_exception_fails_closed(self):
        security = FakeSecurityManager({"file_access": True})
        permissions = FakePermissionManager(
            error=RuntimeError("permission failure")
        )
        policy = AuthorizationPolicy(security, permissions)

        result = policy.authorize_step({
            "action": "create_file",
            "path": "example.txt",
        })

        self.assertFalse(result["allowed"])
        self.assertEqual(result["status"], "blocked")

    def test_valid_boolean_permissions_authorize_action(self):
        policy = self.make_policy(
            security_value=True,
            permission_value=True,
        )

        result = policy.authorize_step({
            "action": "create_file",
            "path": "example.txt",
        })

        self.assertTrue(result["allowed"])
        self.assertEqual(result["status"], "authorized")

    def test_unknown_action_is_blocked(self):
        policy = self.make_policy()

        result = policy.authorize_step({
            "action": "unknown_action",
        })

        self.assertFalse(result["allowed"])

    def test_invalid_plan_is_blocked(self):
        policy = self.make_policy()

        for invalid_plan in (None, {}, [], "invalid"):
            with self.subTest(plan=invalid_plan):
                result = policy.authorize_plan(invalid_plan)
                self.assertFalse(result["allowed"])

    def test_wait_remains_authorized(self):
        policy = self.make_policy(
            security_value=False,
            permission_value=False,
        )

        result = policy.authorize_step({
            "action": "wait",
            "seconds": 1,
        })

        self.assertTrue(result["allowed"])
        self.assertEqual(result["status"], "authorized")


if __name__ == "__main__":
    unittest.main(verbosity=2)
