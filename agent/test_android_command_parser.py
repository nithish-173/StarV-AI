import unittest

from agent.command_parser import CommandParser


class AndroidCommandParserTests(unittest.TestCase):

    def setUp(self):
        self.parser = CommandParser()

    def test_open_whatsapp_on_vivo_slot_one(self):
        self.assertEqual(
            self.parser.parse("Open WhatsApp on my Vivo phone"),
            {
                "intent": "open_android_application",
                "application": "whatsapp",
                "device_slot": 1,
            },
        )

    def test_open_instagram(self):
        self.assertEqual(
            self.parser.parse("Open Instagram"),
            {
                "intent": "open_android_application",
                "application": "instagram",
                "device_slot": None,
            },
        )

    def test_open_calendar(self):
        self.assertEqual(
            self.parser.parse("Open Calendar"),
            {
                "intent": "open_android_application",
                "application": "calendar",
                "device_slot": None,
            },
        )

    def test_close_whatsapp_on_vivo_slot_one(self):
        self.assertEqual(
            self.parser.parse("Close WhatsApp"),
            {
                "intent": "close_android_application",
                "application": "whatsapp",
                "device_slot": 1,
            },
        )

    def test_windows_application_routing_is_preserved(self):
        self.assertEqual(
            self.parser.parse("Open VS Code"),
            {
                "intent": "open_application",
                "application": "VS Code",
            },
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
