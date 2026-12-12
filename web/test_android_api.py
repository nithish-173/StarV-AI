import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from web import api_server


class AndroidDeviceAPITests(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(api_server.app)
        self.manager = MagicMock()

    def test_list_devices_requires_authentication(self):
        response = self.client.get("/api/android/devices")
        self.assertEqual(response.status_code, 401)

    def test_pair_requires_authentication(self):
        response = self.client.post(
            "/api/android/pair",
            json={
                "label": "Test Phone",
                "host": "192.168.1.10",
                "pairing_port": 37123,
                "connect_port": 41235,
                "pairing_code": "123456",
            },
        )
        self.assertEqual(response.status_code, 401)

    def test_reconnect_requires_authentication(self):
        response = self.client.post(
            "/api/android/devices/test-id/reconnect"
        )
        self.assertEqual(response.status_code, 401)

    def test_disconnect_requires_authentication(self):
        response = self.client.post(
            "/api/android/devices/test-id/disconnect"
        )
        self.assertEqual(response.status_code, 401)

    def test_list_devices_uses_authenticated_user(self):
        expected = [
            {
                "device_id": "device-1",
                "slot": 1,
                "label": "Test Phone",
                "serial": "192.168.1.10:41235",
                "model": "Android",
                "status": "connected",
                "approved": True,
                "manual_disconnect": False,
                "last_seen": None,
            }
        ]
        self.manager.list_devices.return_value = expected

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_android_device_manager",
            return_value=self.manager,
        ):
            response = self.client.get("/api/android/devices")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["devices"], expected)
        self.assertEqual(response.json()["max_devices"], 5)
        self.manager.list_devices.assert_called_once_with(7)

    def test_pair_passes_secret_without_returning_it(self):
        self.manager.pair_and_connect.return_value = {
            "device_id": "device-1",
            "slot": 1,
            "label": "Test Phone",
            "serial": "192.168.1.10:41235",
            "status": "connected",
            "message": "Phone paired and connection verified.",
            "adb_message": "connected to 192.168.1.10:41235",
        }

        payload = {
            "label": "Test Phone",
            "host": "192.168.1.10",
            "pairing_port": 37123,
            "connect_port": 41235,
            "pairing_code": "123456",
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_android_device_manager",
            return_value=self.manager,
        ):
            response = self.client.post(
                "/api/android/pair",
                json=payload,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["device_id"], "device-1")
        self.assertNotIn("pairing_code", response.json())
        self.assertNotIn("123456", response.text)
        self.assertNotIn("adb_message", response.json())

        call = self.manager.pair_and_connect.call_args.kwargs
        self.assertEqual(call["user_id"], 7)
        self.assertEqual(call["pairing_code"], "123456")

    def test_pair_rejects_missing_pairing_code(self):
        payload = {
            "label": "Test Phone",
            "host": "192.168.1.10",
            "pairing_port": 37123,
            "connect_port": 41235,
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_android_device_manager",
            return_value=self.manager,
        ):
            response = self.client.post(
                "/api/android/pair",
                json=payload,
            )

        self.assertEqual(response.status_code, 422)
        self.manager.pair_and_connect.assert_not_called()

    def test_reconnect_uses_authenticated_user(self):
        self.manager.reconnect.return_value = {
            "device_id": "device-1",
            "status": "connected",
            "message": "Device connection verified.",
            "adb_message": "connected",
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_android_device_manager",
            return_value=self.manager,
        ):
            response = self.client.post(
                "/api/android/devices/device-1/reconnect"
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "connected")
        self.assertNotIn("adb_message", response.json())
        self.manager.reconnect.assert_called_once_with(7, "device-1")

    def test_disconnect_returns_authorization_revocation(self):
        self.manager.disconnect.return_value = {
            "device_id": "device-1",
            "status": "disconnected_by_user",
            "authorization_revoked": True,
            "message": "Device authorization revoked.",
            "adb_message": "disconnected",
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_android_device_manager",
            return_value=self.manager,
        ):
            response = self.client.post(
                "/api/android/devices/device-1/disconnect"
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["authorization_revoked"])
        self.assertNotIn("adb_message", response.json())
        self.manager.disconnect.assert_called_once_with(7, "device-1")


    def test_available_devices_requires_authentication(self):
        response = self.client.get("/api/android/available")
        self.assertEqual(response.status_code, 401)

    def test_available_devices_uses_authenticated_session(self):
        expected = [
            {
                "serial": "172.20.32.244:39589",
                "model": "V2544",
                "product": "V2545Li",
                "device": "V2545L",
                "status": "device",
            }
        ]
        self.manager.detect_connected_devices.return_value = expected

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_android_device_manager",
            return_value=self.manager,
        ):
            response = self.client.get("/api/android/available")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["devices"], expected)
        self.manager.detect_connected_devices.assert_called_once_with(7)
    def test_register_existing_requires_authentication(self):
        response = self.client.post(
            "/api/android/register-existing",
            json={
                "serial": "172.20.32.244:39589",
                "slot": 1,
                "label": "Vivo Phone",
            },
        )
        self.assertEqual(response.status_code, 401)

    def test_register_existing_uses_authenticated_user(self):
        self.manager.register_existing_device.return_value = {
            "device_id": "vivo-device-1",
            "slot": 1,
            "label": "Vivo Phone",
            "serial": "172.20.32.244:39589",
            "model": "V2544",
            "status": "connected",
            "message": "Existing Android device registered successfully.",
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_android_device_manager",
            return_value=self.manager,
        ):
            response = self.client.post(
                "/api/android/register-existing",
                json={
                    "serial": "172.20.32.244:39589",
                    "slot": 1,
                    "label": "Vivo Phone",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["slot"], 1)
        self.assertEqual(response.json()["model"], "V2544")
        self.manager.register_existing_device.assert_called_once_with(
            user_id=7,
            serial="172.20.32.244:39589",
            slot=1,
            label="Vivo Phone",
        )

    def test_register_existing_rejects_invalid_slot(self):
        response = self.client.post(
            "/api/android/register-existing",
            json={
                "serial": "172.20.32.244:39589",
                "slot": 6,
                "label": "Vivo Phone",
            },
        )
        self.assertEqual(response.status_code, 422)

    def test_device_info_requires_authentication(self):
        response = self.client.get(
            "/api/android/devices/device-1/info"
        )

        self.assertEqual(response.status_code, 401)

    def test_device_info_uses_authenticated_user_and_device(self):
        expected = {
            "device_id": "device-1",
            "slot": 1,
            "label": "Vivo Phone",
            "manufacturer": "vivo",
            "model": "V2544",
            "android_version": "16",
            "android_sdk": "36",
            "status": "connected",
            "battery": {
                "level": 87,
                "charging_status": "charging",
                "plugged": "usb",
                "temperature_celsius": 31.5,
            },
        }

        self.manager.get_device_info.return_value = expected

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_android_device_manager",
            return_value=self.manager,
        ):
            response = self.client.get(
                "/api/android/devices/device-1/info"
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)
        self.manager.get_device_info.assert_called_once_with(
            user_id=7,
            device_id="device-1",
        )

    def test_device_info_returns_safe_error_for_rejected_device(self):
        self.manager.get_device_info.side_effect = (
            api_server.AndroidDeviceError(
                "Device is not currently connected."
            )
        )

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "get_android_device_manager",
            return_value=self.manager,
        ):
            response = self.client.get(
                "/api/android/devices/device-1/info"
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"],
            "Device is not currently connected.",
        )


if __name__ == "__main__":
    unittest.main()
