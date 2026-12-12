import unittest

from security.authorization_policy import AuthorizationPolicy


class FakeSecurityManager:
    def is_enabled(self, name):
        return name == "external_application_access"


class FakePermissionManager:
    def __init__(self, permissions=None):
        self.permissions = permissions or {}

    def is_allowed(self, name):
        return self.permissions.get(name, False)


class AndroidAuthorizationTests(unittest.TestCase):

    def make_policy(self, permissions=None):
        return AuthorizationPolicy(
            FakeSecurityManager(),
            FakePermissionManager(permissions),
        )

    def test_whatsapp_open_requires_specific_permission(self):
        result = self.make_policy().authorize_step({
            "action": "open_android_application",
            "application": "whatsapp",
            "device_slot": 1,
        })
        self.assertFalse(result["allowed"])

    def test_whatsapp_close_requires_specific_permission(self):
        result = self.make_policy().authorize_step({
            "action": "close_android_application",
            "application": "whatsapp",
            "device_slot": 1,
        })
        self.assertFalse(result["allowed"])

    def test_instagram_open_requires_specific_permission(self):
        result = self.make_policy().authorize_step({
            "action": "open_android_application",
            "application": "instagram",
            "device_slot": None,
        })
        self.assertFalse(result["allowed"])

    def test_calendar_open_requires_specific_permission(self):
        result = self.make_policy().authorize_step({
            "action": "open_android_application",
            "application": "calendar",
            "device_slot": None,
        })
        self.assertFalse(result["allowed"])

    def test_authorized_whatsapp_open(self):
        result = self.make_policy({
            "Android WhatsApp Open": True,
        }).authorize_step({
            "action": "open_android_application",
            "application": "whatsapp",
            "device_slot": 1,
        })
        self.assertTrue(result["allowed"])

    def test_authorized_whatsapp_close(self):
        result = self.make_policy({
            "Android WhatsApp Close": True,
        }).authorize_step({
            "action": "close_android_application",
            "application": "whatsapp",
            "device_slot": 1,
        })
        self.assertTrue(result["allowed"])

    def test_authorized_instagram_open(self):
        result = self.make_policy({
            "Android Instagram Open": True,
        }).authorize_step({
            "action": "open_android_application",
            "application": "instagram",
            "device_slot": None,
        })
        self.assertTrue(result["allowed"])

    def test_authorized_calendar_open(self):
        result = self.make_policy({
            "Android Calendar Open": True,
        }).authorize_step({
            "action": "open_android_application",
            "application": "calendar",
            "device_slot": None,
        })
        self.assertTrue(result["allowed"])

    def test_instagram_close_is_always_denied(self):
        result = self.make_policy({
            "Android Instagram Close": True,
        }).authorize_step({
            "action": "close_android_application",
            "application": "instagram",
            "device_slot": None,
        })
        self.assertFalse(result["allowed"])

    def test_unsupported_android_application_is_denied(self):
        result = self.make_policy({
            "Android Chrome Open": True,
        }).authorize_step({
            "action": "open_android_application",
            "application": "chrome",
            "device_slot": None,
        })
        self.assertFalse(result["allowed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
