import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from web import api_server


class SecuritySettingsAPITests(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(api_server.app)
        self.temp_dir = tempfile.TemporaryDirectory()

        self.security_manager = api_server.personal_ai.security_manager
        self.original_file = self.security_manager.security_file
        self.original_settings = self.security_manager.get_settings()

        self.security_manager.security_file = (
            Path(self.temp_dir.name) / "security_settings.json"
        )
        self.security_manager.settings = dict(
            self.security_manager.DEFAULT_SETTINGS
        )
        self.security_manager._save()

    def tearDown(self):
        self.security_manager.security_file = self.original_file
        self.security_manager.settings = dict(self.original_settings)
        self.temp_dir.cleanup()
        self.client.close()

    def authenticate(self):
        return self.client.get(
            "/api/security/settings",
            headers={"X-Test-Authentication": "not-used"},
        )

    def test_get_requires_authentication(self):
        response = self.client.get("/api/security/settings")
        self.assertEqual(response.status_code, 401)

    def test_update_requires_authentication(self):
        response = self.client.put(
            "/api/security/settings/computer_control",
            json={"enabled": True},
        )
        self.assertEqual(response.status_code, 401)

    def test_authenticated_get_returns_all_settings(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ):
            response = self.client.get("/api/security/settings")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            set(response.json()["settings"]),
            set(self.security_manager.DEFAULT_SETTINGS),
        )

    def test_update_enables_setting(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ):
            response = self.client.put(
                "/api/security/settings/computer_control",
                json={"enabled": True},
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(
            response.json()["settings"]["computer_control"]
        )

    def test_update_disables_setting(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ):
            response = self.client.put(
                "/api/security/settings/file_access",
                json={"enabled": False},
            )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(
            response.json()["settings"]["file_access"]
        )

    def test_unknown_setting_is_rejected(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ):
            response = self.client.put(
                "/api/security/settings/unknown_setting",
                json={"enabled": True},
            )

        self.assertEqual(response.status_code, 404)

    def test_string_boolean_is_rejected(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ):
            response = self.client.put(
                "/api/security/settings/computer_control",
                json={"enabled": "true"},
            )

        self.assertEqual(response.status_code, 422)

    def test_integer_boolean_is_rejected(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ):
            response = self.client.put(
                "/api/security/settings/computer_control",
                json={"enabled": 1},
            )

        self.assertEqual(response.status_code, 422)

    def test_updated_setting_is_persisted(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ):
            response = self.client.put(
                "/api/security/settings/computer_control",
                json={"enabled": True},
            )

        self.assertEqual(response.status_code, 200)

        import json
        with open(
            self.security_manager.security_file,
            "r",
            encoding="utf-8",
        ) as file:
            saved = json.load(file)

        self.assertTrue(saved["computer_control"])


if __name__ == "__main__":
    unittest.main()
