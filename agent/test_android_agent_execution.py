import unittest
from unittest.mock import Mock

from agent.agent import PersonalAIAgent
from security.authorization_policy import AuthorizationPolicy


class FakeSecurityManager:
    def is_enabled(self, name):
        return name == "external_application_access"


class FakePermissionManager:
    ALLOWED = {
        "Android WhatsApp Open",
        "Android WhatsApp Close",
        "Android Instagram Open",
        "Android Calendar Open",
        "VS Code",
    }

    def is_allowed(self, name):
        return name in self.ALLOWED


class AndroidAgentExecutionTests(unittest.TestCase):

    def make_agent(self):
        agent = PersonalAIAgent.__new__(PersonalAIAgent)

        agent.authorization_policy = AuthorizationPolicy(
            FakeSecurityManager(),
            FakePermissionManager(),
        )

        agent.build_approval = Mock()
        agent.verifier = Mock()
        agent.verifier.verify.return_value = {
            "verified": True,
            "reason": "Mock verification passed",
        }

        return agent

    def make_android_manager(self):
        manager = Mock()

        manager.resolve_target_device.return_value = {
            "device_id": "mock-vivo-device",
            "slot": 1,
            "label": "Vivo Phone",
            "serial": "mock-serial",
            "model": "V2544",
        }

        manager.open_application.return_value = {
            "status": "success",
            "action": "open_android_application",
        }

        manager.close_application.return_value = {
            "status": "success",
            "action": "close_android_application",
        }

        return manager

    def test_android_open_rejected_without_authenticated_user(self):
        agent = self.make_agent()
        manager = self.make_android_manager()

        result = agent.execute(
            [{
                "action": "open_android_application",
                "application": "whatsapp",
                "device_slot": 1,
            }],
            android_device_manager=manager,
        )

        self.assertEqual(result[0]["status"], "blocked")
        manager.resolve_target_device.assert_not_called()
        manager.open_application.assert_not_called()

    def test_android_open_rejected_without_device_manager(self):
        agent = self.make_agent()

        result = agent.execute(
            [{
                "action": "open_android_application",
                "application": "whatsapp",
                "device_slot": 1,
            }],
            user_id=7,
        )

        self.assertEqual(result[0]["status"], "blocked")

    def test_whatsapp_open_uses_authenticated_user_and_slot_one(self):
        agent = self.make_agent()
        manager = self.make_android_manager()

        result = agent.execute(
            [{
                "action": "open_android_application",
                "application": "whatsapp",
                "device_slot": 1,
            }],
            user_id=7,
            android_device_manager=manager,
        )

        manager.resolve_target_device.assert_called_once_with(7, 1)

        manager.open_application.assert_called_once_with(
            7,
            "mock-vivo-device",
            "whatsapp",
        )

        self.assertEqual(result[0]["status"], "success")

    def test_whatsapp_close_uses_force_stop_manager_method(self):
        agent = self.make_agent()
        manager = self.make_android_manager()

        result = agent.execute(
            [{
                "action": "close_android_application",
                "application": "whatsapp",
                "device_slot": 1,
            }],
            user_id=7,
            android_device_manager=manager,
        )

        manager.resolve_target_device.assert_called_once_with(7, 1)

        manager.close_application.assert_called_once_with(
            7,
            "mock-vivo-device",
            "whatsapp",
        )

        manager.open_application.assert_not_called()
        self.assertEqual(result[0]["status"], "success")

    def test_instagram_open_uses_unambiguous_device_resolution(self):
        agent = self.make_agent()
        manager = self.make_android_manager()

        result = agent.execute(
            [{
                "action": "open_android_application",
                "application": "instagram",
                "device_slot": None,
            }],
            user_id=7,
            android_device_manager=manager,
        )

        manager.resolve_target_device.assert_called_once_with(7, None)

        manager.open_application.assert_called_once_with(
            7,
            "mock-vivo-device",
            "instagram",
        )

        self.assertEqual(result[0]["status"], "success")

    def test_calendar_open_uses_unambiguous_device_resolution(self):
        agent = self.make_agent()
        manager = self.make_android_manager()

        result = agent.execute(
            [{
                "action": "open_android_application",
                "application": "calendar",
                "device_slot": None,
            }],
            user_id=7,
            android_device_manager=manager,
        )

        manager.resolve_target_device.assert_called_once_with(7, None)

        manager.open_application.assert_called_once_with(
            7,
            "mock-vivo-device",
            "calendar",
        )

        self.assertEqual(result[0]["status"], "success")

    def test_windows_application_execution_remains_unchanged(self):
        agent = self.make_agent()
        agent.executor = Mock()

        agent.executor.open_application.return_value = {
            "status": "success",
            "action": "open_application",
        }

        result = agent.execute([{
            "action": "open_application",
            "application": "VS Code",
        }])

        agent.executor.open_application.assert_called_once_with("VS Code")
        self.assertEqual(result[0]["status"], "success")


if __name__ == "__main__":
    unittest.main(verbosity=2)

