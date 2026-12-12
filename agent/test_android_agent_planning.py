import unittest

from agent.agent import PersonalAIAgent
from agent.command_parser import CommandParser


class AndroidAgentPlanningTests(unittest.TestCase):

    def setUp(self):
        self.agent = PersonalAIAgent.__new__(PersonalAIAgent)
        self.agent.parser = CommandParser()

    def test_plan_open_whatsapp_on_vivo(self):
        self.assertEqual(
            self.agent.plan("Open WhatsApp on my Vivo phone"),
            [{
                "step": 1,
                "action": "open_android_application",
                "application": "whatsapp",
                "device_slot": 1,
            }],
        )

    def test_plan_open_instagram(self):
        self.assertEqual(
            self.agent.plan("Open Instagram"),
            [{
                "step": 1,
                "action": "open_android_application",
                "application": "instagram",
                "device_slot": None,
            }],
        )

    def test_plan_open_calendar(self):
        self.assertEqual(
            self.agent.plan("Open Calendar"),
            [{
                "step": 1,
                "action": "open_android_application",
                "application": "calendar",
                "device_slot": None,
            }],
        )

    def test_plan_close_whatsapp(self):
        self.assertEqual(
            self.agent.plan("Close WhatsApp"),
            [{
                "step": 1,
                "action": "close_android_application",
                "application": "whatsapp",
                "device_slot": 1,
            }],
        )

    def test_windows_application_plan_is_preserved(self):
        self.assertEqual(
            self.agent.plan("Open VS Code"),
            [{
                "step": 1,
                "action": "open_application",
                "application": "VS Code",
            }],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
