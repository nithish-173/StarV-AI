import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from tools.android_device_manager import (
    AndroidDeviceError,
    AndroidDeviceManager,
)


class AndroidDeviceManagerTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.adb = self.root / "adb.exe"
        self.adb.touch()

        self.manager = AndroidDeviceManager(
            adb_path=self.adb,
            registry_path=self.root / "devices.json",
        )

        self.user_id = 7

    def tearDown(self):
        self.temp_dir.cleanup()

    def add_device(self, index):
        registry = self.manager._load_registry()

        registry["devices"].append({
            "device_id": f"device-{index}",
            "slot": index,
            "user_id": self.user_id,
            "label": f"Phone {index}",
            "serial": f"192.168.1.{index}:5555",
            "model": "Android",
            "approved": True,
            "manual_disconnect": False,
            "created_at": "test",
            "last_seen": None,
        })

        self.manager._save_registry(registry)

    def test_manager_creates_empty_registry(self):
        data = self.manager._load_registry()
        self.assertEqual(data["devices"], [])

    def test_registry_limits_to_five_devices(self):
        for index in range(1, 6):
            self.add_device(index)

        self.assertEqual(
            len(self.manager._load_registry()["devices"]),
            5,
        )

    def test_list_devices_is_user_scoped(self):
        self.add_device(1)

        devices = self.manager.list_devices(8)
        self.assertEqual(devices, [])

    def test_manual_disconnect_revokes_authorization(self):
        self.add_device(1)

        with patch.object(
            self.manager,
            "_run_adb",
            return_value={"returncode": 0, "stdout": "disconnected", "stderr": ""},
        ):
            result = self.manager.disconnect(self.user_id, "device-1")

        self.assertTrue(result["authorization_revoked"])

        record = self.manager._load_registry()["devices"][0]
        self.assertFalse(record["approved"])
        self.assertTrue(record["manual_disconnect"])

    def test_reconnect_rejected_after_manual_disconnect(self):
        self.add_device(1)

        registry = self.manager._load_registry()
        registry["devices"][0]["approved"] = False
        registry["devices"][0]["manual_disconnect"] = True
        self.manager._save_registry(registry)

        with self.assertRaises(AndroidDeviceError):
            self.manager.reconnect(self.user_id, "device-1")

    def test_disconnect_revokes_before_adb_failure(self):
        self.add_device(1)

        with patch.object(
            self.manager,
            "_run_adb",
            side_effect=AndroidDeviceError("ADB unavailable"),
        ):
            with self.assertRaises(AndroidDeviceError):
                self.manager.disconnect(self.user_id, "device-1")

        record = self.manager._load_registry()["devices"][0]
        self.assertFalse(record["approved"])
        self.assertTrue(record["manual_disconnect"])

    def test_remove_device_removes_registry_record(self):
        self.add_device(1)

        with patch.object(
            self.manager,
            "_run_adb",
            return_value={
                "returncode": 0,
                "stdout": "disconnected",
                "stderr": "",
            },
        ) as mock_adb:
            result = self.manager.remove_device(
                self.user_id,
                "device-1",
            )

        mock_adb.assert_called_once_with(
            ["disconnect", "192.168.1.1:5555"]
        )

        self.assertEqual(result["status"], "removed")
        self.assertEqual(result["slot"], 1)
        self.assertEqual(self.manager._load_registry()["devices"], [])

    def test_remove_device_retains_registry_on_adb_failure(self):
        self.add_device(1)

        with patch.object(
            self.manager,
            "_run_adb",
            return_value={
                "returncode": 1,
                "stdout": "",
                "stderr": "ADB disconnect failed",
            },
        ):
            with self.assertRaises(AndroidDeviceError):
                self.manager.remove_device(
                    self.user_id,
                    "device-1",
                )

        devices = self.manager._load_registry()["devices"]

        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["device_id"], "device-1")
        self.assertTrue(devices[0]["approved"])

    def test_remove_device_rejects_another_users_device(self):
        self.add_device(1)

        with patch.object(self.manager, "_run_adb") as mock_adb:
            with self.assertRaises(AndroidDeviceError):
                self.manager.remove_device(8, "device-1")

        mock_adb.assert_not_called()
        self.assertEqual(
            len(self.manager._load_registry()["devices"]),
            1,
        )
    def test_pairing_code_is_not_saved(self):
        pairing_code = "123456"

        with patch.object(
            self.manager,
            "_run_adb",
            return_value={"returncode": 0, "stdout": "paired", "stderr": ""},
        ) as mock_adb, patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={
                "192.168.1.10:5555": {
                    "serial": "192.168.1.10:5555",
                    "state": "device",
                    "model": "TestPhone",
                    "product": "",
                    "device": "",
                }
            },
        ):
            result = self.manager.pair_and_connect(
                self.user_id,
                "Test Phone",
                "192.168.1.10",
                37123,
                5555,
                pairing_code,
            )

        self.assertEqual(result["status"], "connected")

        registry_text = self.manager.registry_path.read_text(
            encoding="utf-8"
        )
        self.assertNotIn(pairing_code, registry_text)

        pair_call = mock_adb.call_args_list[0]
        self.assertEqual(pair_call.args[0][-1], pairing_code)

    def test_invalid_ip_is_rejected(self):
        with self.assertRaises(AndroidDeviceError):
            self.manager.pair_and_connect(
                self.user_id,
                "Test Phone",
                "not-an-ip",
                37123,
                5555,
                "123456",
            )

    def test_invalid_user_id_is_rejected(self):
        with self.assertRaises(AndroidDeviceError):
            self.manager.list_devices(0)



    def test_device_limit_is_per_user(self):
        for index in range(1, 6):
            self.add_device(index)

        with patch.object(
            self.manager,
            "_run_adb",
            return_value={"returncode": 0, "stdout": "paired", "stderr": ""},
        ), patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={
                "192.168.1.20:5555": {
                    "serial": "192.168.1.20:5555",
                    "state": "device",
                    "model": "UserEightPhone",
                    "product": "",
                    "device": "",
                }
            },
        ):
            result = self.manager.pair_and_connect(
                8,
                "User Eight Phone",
                "192.168.1.20",
                37123,
                5555,
                "123456",
            )

        self.assertEqual(result["slot"], 1)
        self.assertEqual(result["status"], "connected")

    def test_fresh_pairing_restores_manual_disconnect_authorization(self):
        self.add_device(1)

        registry = self.manager._load_registry()
        original_id = registry["devices"][0]["device_id"]
        original_slot = registry["devices"][0]["slot"]
        registry["devices"][0]["approved"] = False
        registry["devices"][0]["manual_disconnect"] = True
        self.manager._save_registry(registry)

        with patch.object(
            self.manager,
            "_run_adb",
            return_value={"returncode": 0, "stdout": "paired", "stderr": ""},
        ), patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={
                "192.168.1.1:5555": {
                    "serial": "192.168.1.1:5555",
                    "state": "device",
                    "model": "ReauthorizedPhone",
                    "product": "",
                    "device": "",
                }
            },
        ):
            result = self.manager.pair_and_connect(
                self.user_id,
                "Phone 1",
                "192.168.1.1",
                37123,
                5555,
                "654321",
            )

        updated = self.manager._load_registry()["devices"][0]

        self.assertEqual(result["status"], "connected")
        self.assertEqual(updated["device_id"], original_id)
        self.assertEqual(updated["slot"], original_slot)
        self.assertTrue(updated["approved"])
        self.assertFalse(updated["manual_disconnect"])
        self.assertIn("reauthorized_at", updated)

    def test_detect_connected_devices_only_returns_ready_devices(self):
        connected = {
            "172.20.32.244:39589": {
                "serial": "172.20.32.244:39589",
                "state": "device",
                "model": "V2544",
                "product": "V2545Li",
                "device": "V2545L",
            },
            "192.168.1.20:5555": {
                "serial": "192.168.1.20:5555",
                "state": "offline",
                "model": "OfflinePhone",
                "product": "",
                "device": "",
            },
            "192.168.1.21:5555": {
                "serial": "192.168.1.21:5555",
                "state": "unauthorized",
                "model": "UnauthorizedPhone",
                "product": "",
                "device": "",
            },
        }

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value=connected,
        ):
            devices = self.manager.detect_connected_devices(self.user_id)

        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["serial"], "172.20.32.244:39589")
        self.assertEqual(devices[0]["model"], "V2544")
        self.assertEqual(devices[0]["status"], "device")

    def test_detection_does_not_modify_registry(self):
        self.add_device(1)
        before = self.manager._load_registry()

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={
                "172.20.32.244:39589": {
                    "serial": "172.20.32.244:39589",
                    "state": "device",
                    "model": "V2544",
                    "product": "V2545Li",
                    "device": "V2545L",
                }
            },
        ), patch.object(
            self.manager,
            "_save_registry",
        ) as save_registry:
            self.manager.detect_connected_devices(self.user_id)

        after = self.manager._load_registry()

        self.assertEqual(after, before)
        save_registry.assert_not_called()
    def test_detection_excludes_devices_registered_to_current_user(self):
        self.add_device(1)
        registered_serial = "192.168.1.1:5555"

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={
                registered_serial: {
                    "serial": registered_serial,
                    "state": "device",
                    "model": "RegisteredPhone",
                    "product": "",
                    "device": "",
                }
            },
        ):
            devices = self.manager.detect_connected_devices(self.user_id)

        self.assertEqual(devices, [])

    def test_detection_excludes_devices_registered_to_other_users(self):
        self.add_device(1)

        registry = self.manager._load_registry()
        registry["devices"][0]["user_id"] = 8
        registry["devices"][0]["serial"] = "172.20.32.244:39589"
        self.manager._save_registry(registry)

        serial = "172.20.32.244:39589"

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={
                serial: {
                    "serial": serial,
                    "state": "device",
                    "model": "V2544",
                    "product": "V2545Li",
                    "device": "V2545L",
                }
            },
        ):
            devices = self.manager.detect_connected_devices(self.user_id)

        self.assertEqual(devices, [])
    def test_register_existing_device_in_requested_slot(self):
        serial = "172.20.32.244:39589"
        actual = {
            serial: {
                "serial": serial,
                "state": "device",
                "model": "V2544",
                "product": "V2545Li",
                "device": "V2545L",
            }
        }

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value=actual,
        ), patch.object(
            self.manager,
            "_run_adb",
        ) as run_adb:
            result = self.manager.register_existing_device(
                self.user_id,
                serial,
                1,
                "Vivo Phone",
            )

        self.assertEqual(result["slot"], 1)
        self.assertEqual(result["serial"], serial)
        self.assertEqual(result["model"], "V2544")
        self.assertEqual(result["status"], "connected")

        record = self.manager._load_registry()["devices"][0]
        self.assertTrue(record["approved"])
        self.assertFalse(record["manual_disconnect"])
        self.assertEqual(record["user_id"], self.user_id)
        self.assertEqual(record["slot"], 1)

        # Registration must never pair, connect, or disconnect ADB.
        run_adb.assert_not_called()

    def test_register_existing_device_rejects_occupied_slot(self):
        self.add_device(1)
        serial = "172.20.32.244:39589"

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={
                serial: {
                    "serial": serial,
                    "state": "device",
                    "model": "V2544",
                    "product": "V2545Li",
                    "device": "V2545L",
                }
            },
        ), self.assertRaises(AndroidDeviceError):
            self.manager.register_existing_device(
                self.user_id,
                serial,
                1,
                "Vivo Phone",
            )

    def test_register_existing_device_rejects_disconnected_device(self):
        serial = "172.20.32.244:39589"

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={},
        ), self.assertRaises(AndroidDeviceError):
            self.manager.register_existing_device(
                self.user_id,
                serial,
                1,
                "Vivo Phone",
            )

        self.assertEqual(
            self.manager._load_registry()["devices"],
            [],
        )

    def test_register_existing_device_rejects_duplicate_serial(self):
        self.add_device(1)
        serial = "192.168.1.1:5555"

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={
                serial: {
                    "serial": serial,
                    "state": "device",
                    "model": "Android",
                    "product": "",
                    "device": "",
                }
            },
        ), self.assertRaises(AndroidDeviceError):
            self.manager.register_existing_device(
                self.user_id,
                serial,
                2,
                "Another Phone",
            )

    def test_get_device_info_returns_device_and_battery_details(self):
        self.add_device(1)

        serial = "192.168.1.1:5555"
        commands = [
            {"returncode": 0, "stdout": "vivo", "stderr": ""},
            {"returncode": 0, "stdout": "V2544", "stderr": ""},
            {"returncode": 0, "stdout": "16", "stderr": ""},
            {"returncode": 0, "stdout": "36", "stderr": ""},
            {
                "returncode": 0,
                "stdout": (
                    "Current Battery Service state:\n"
                    "  AC powered: false\n"
                    "  USB powered: true\n"
                    "  Wireless powered: false\n"
                    "  status: 2\n"
                    "  level: 87\n"
                    "  temperature: 315\n"
                    "  plugged: 2\n"
                ),
                "stderr": "",
            },
        ]

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={
                serial: {"state": "device", "model": "V2544"}
            },
        ), patch.object(
            self.manager,
            "_run_adb",
            side_effect=commands,
        ) as run_adb:
            result = self.manager.get_device_info(
                self.user_id, "device-1"
            )

        self.assertEqual(result["slot"], 1)
        self.assertEqual(result["manufacturer"], "vivo")
        self.assertEqual(result["model"], "V2544")
        self.assertEqual(result["android_version"], "16")
        self.assertEqual(result["android_sdk"], "36")
        self.assertEqual(result["status"], "connected")
        self.assertEqual(result["battery"]["level"], 87)
        self.assertEqual(result["battery"]["charging_status"], "charging")
        self.assertEqual(result["battery"]["plugged"], "usb")
        self.assertEqual(result["battery"]["temperature_celsius"], 31.5)
        self.assertEqual(run_adb.call_count, 5)

    def test_get_device_info_rejects_another_users_device(self):
        self.add_device(1)

        registry = self.manager._load_registry()
        registry["devices"][0]["user_id"] = 999
        self.manager._save_registry(registry)

        with patch.object(
            self.manager, "_get_adb_devices"
        ) as get_devices, self.assertRaises(AndroidDeviceError):
            self.manager.get_device_info(self.user_id, "device-1")

        get_devices.assert_not_called()

    def test_get_device_info_rejects_manual_disconnect(self):
        self.add_device(1)

        registry = self.manager._load_registry()
        registry["devices"][0]["manual_disconnect"] = True
        self.manager._save_registry(registry)

        with patch.object(
            self.manager, "_get_adb_devices"
        ) as get_devices, self.assertRaises(AndroidDeviceError):
            self.manager.get_device_info(self.user_id, "device-1")

        get_devices.assert_not_called()

    def test_get_device_info_rejects_disconnected_device(self):
        self.add_device(1)

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={},
        ), patch.object(
            self.manager, "_run_adb"
        ) as run_adb, self.assertRaises(AndroidDeviceError):
            self.manager.get_device_info(self.user_id, "device-1")

        run_adb.assert_not_called()

    def test_get_device_info_rejects_adb_property_failure(self):
        self.add_device(1)

        serial = "192.168.1.1:5555"

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={
                serial: {"state": "device", "model": "Android"}
            },
        ), patch.object(
            self.manager,
            "_run_adb",
            return_value={
                "returncode": 1,
                "stdout": "",
                "stderr": "private adb error",
            },
        ), self.assertRaises(AndroidDeviceError):
            self.manager.get_device_info(self.user_id, "device-1")


    def test_open_whatsapp_uses_allowlisted_package(self):
        self.add_device(1)
        serial = "192.168.1.1:5555"

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={serial: {"state": "device"}},
        ), patch.object(
            self.manager,
            "_run_adb",
            side_effect=[
                {"returncode": 0, "stdout": "package:/data/app/com.whatsapp/base.apk", "stderr": ""},
                {"returncode": 0, "stdout": "Events injected: 1", "stderr": ""},
            ],
        ) as run_adb:
            result = self.manager.open_application(
                self.user_id, "device-1", "WhatsApp"
            )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["package"], "com.whatsapp")
        self.assertEqual(
            run_adb.call_args_list[1].args[0][-5:],
            [
                "-p",
                "com.whatsapp",
                "-c",
                "android.intent.category.LAUNCHER",
                "1",
            ],
        )

    def test_close_whatsapp_uses_force_stop(self):
        self.add_device(1)
        serial = "192.168.1.1:5555"

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={serial: {"state": "device"}},
        ), patch.object(
            self.manager,
            "_run_adb",
            return_value={"returncode": 0, "stdout": "", "stderr": ""},
        ) as run_adb:
            result = self.manager.close_application(
                self.user_id, "device-1", "WhatsApp"
            )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["package"], "com.whatsapp")
        self.assertEqual(
            run_adb.call_args.args[0][-4:],
            ["shell", "am", "force-stop", "com.whatsapp"],
        )

    def test_open_instagram_uses_allowlisted_package(self):
        self.add_device(1)
        serial = "192.168.1.1:5555"

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={serial: {"state": "device"}},
        ), patch.object(
            self.manager,
            "_run_adb",
            side_effect=[
                {"returncode": 0, "stdout": "package:/data/app/instagram/base.apk", "stderr": ""},
                {"returncode": 0, "stdout": "Events injected: 1", "stderr": ""},
            ],
        ):
            result = self.manager.open_application(
                self.user_id, "device-1", "Instagram"
            )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["package"], "com.instagram.android")

    def test_instagram_close_is_rejected(self):
        self.add_device(1)

        with patch.object(
            self.manager, "_get_adb_devices"
        ) as get_devices, self.assertRaises(AndroidDeviceError):
            self.manager.close_application(
                self.user_id, "device-1", "Instagram"
            )

        get_devices.assert_not_called()

    def test_unsupported_application_is_rejected(self):
        with patch.object(
            self.manager, "_get_adb_devices"
        ) as get_devices, self.assertRaises(AndroidDeviceError):
            self.manager.open_application(
                self.user_id, "device-1", "YouTube"
            )

        get_devices.assert_not_called()

    def test_app_control_rejects_another_users_device(self):
        self.add_device(1)

        registry = self.manager._load_registry()
        registry["devices"][0]["user_id"] = 999
        self.manager._save_registry(registry)

        with patch.object(
            self.manager, "_get_adb_devices"
        ) as get_devices, self.assertRaises(AndroidDeviceError):
            self.manager.open_application(
                self.user_id, "device-1", "WhatsApp"
            )

        get_devices.assert_not_called()

    def test_app_control_rejects_disconnected_device(self):
        self.add_device(1)

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={},
        ), patch.object(
            self.manager, "_run_adb"
        ) as run_adb, self.assertRaises(AndroidDeviceError):
            self.manager.open_application(
                self.user_id, "device-1", "WhatsApp"
            )

        run_adb.assert_not_called()

# ANDROID TARGET DEVICE RESOLUTION TESTS
    # --------------------------------------------------

    def test_resolve_target_device_selects_explicit_slot(self):
        self.add_device(1)
        self.add_device(2)

        connected = {
            "192.168.1.1:5555": {"state": "device"},
            "192.168.1.2:5555": {"state": "device"},
        }

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value=connected,
        ):
            result = self.manager.resolve_target_device(
                self.user_id,
                device_slot=1,
            )

        self.assertEqual(result["device_id"], "device-1")
        self.assertEqual(result["slot"], 1)

    def test_resolve_target_device_selects_only_connected_device(self):
        self.add_device(1)
        self.add_device(2)

        connected = {
            "192.168.1.2:5555": {"state": "device"},
        }

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value=connected,
        ):
            result = self.manager.resolve_target_device(self.user_id)

        self.assertEqual(result["device_id"], "device-2")

    def test_resolve_target_device_rejects_multiple_connected_devices(self):
        self.add_device(1)
        self.add_device(2)

        connected = {
            "192.168.1.1:5555": {"state": "device"},
            "192.168.1.2:5555": {"state": "device"},
        }

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value=connected,
        ):
            with self.assertRaises(AndroidDeviceError):
                self.manager.resolve_target_device(self.user_id)

    def test_resolve_target_device_rejects_no_connected_devices(self):
        self.add_device(1)

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={},
        ):
            with self.assertRaises(AndroidDeviceError):
                self.manager.resolve_target_device(self.user_id)

    def test_resolve_target_device_does_not_modify_registry(self):
        self.add_device(1)

        before = self.manager._load_registry()

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={
                "192.168.1.1:5555": {"state": "device"},
            },
        ):
            self.manager.resolve_target_device(
                self.user_id,
                device_slot=1,
            )

        after = self.manager._load_registry()
        self.assertEqual(before, after)


    # --------------------------------------------------
    # ANDROID TARGET DEVICE RESOLUTION TESTS
    # --------------------------------------------------

    def test_resolve_target_device_selects_explicit_slot(self):
        self.add_device(1)
        self.add_device(2)

        connected = {
            "192.168.1.1:5555": {"state": "device"},
            "192.168.1.2:5555": {"state": "device"},
        }

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value=connected,
        ):
            result = self.manager.resolve_target_device(
                self.user_id,
                device_slot=1,
            )

        self.assertEqual(result["device_id"], "device-1")
        self.assertEqual(result["slot"], 1)

    def test_resolve_target_device_selects_only_connected_device(self):
        self.add_device(1)
        self.add_device(2)

        connected = {
            "192.168.1.2:5555": {"state": "device"},
        }

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value=connected,
        ):
            result = self.manager.resolve_target_device(self.user_id)

        self.assertEqual(result["device_id"], "device-2")

    def test_resolve_target_device_rejects_multiple_connected_devices(self):
        self.add_device(1)
        self.add_device(2)

        connected = {
            "192.168.1.1:5555": {"state": "device"},
            "192.168.1.2:5555": {"state": "device"},
        }

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value=connected,
        ):
            with self.assertRaises(AndroidDeviceError):
                self.manager.resolve_target_device(self.user_id)

    def test_resolve_target_device_rejects_no_connected_devices(self):
        self.add_device(1)

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={},
        ):
            with self.assertRaises(AndroidDeviceError):
                self.manager.resolve_target_device(self.user_id)

    def test_resolve_target_device_does_not_modify_registry(self):
        self.add_device(1)

        before = self.manager._load_registry()

        with patch.object(
            self.manager,
            "_get_adb_devices",
            return_value={
                "192.168.1.1:5555": {"state": "device"},
            },
        ):
            self.manager.resolve_target_device(
                self.user_id,
                device_slot=1,
            )

        after = self.manager._load_registry()
        self.assertEqual(before, after)



    def test_reconnect_rejects_another_users_device(self):
        self.add_device(1)

        with patch.object(self.manager, "_run_adb") as mock_adb:
            with self.assertRaises(AndroidDeviceError):
                self.manager.reconnect(8, "device-1")

        mock_adb.assert_not_called()

    def test_disconnect_rejects_another_users_device(self):
        self.add_device(1)

        with patch.object(self.manager, "_run_adb") as mock_adb:
            with self.assertRaises(AndroidDeviceError):
                self.manager.disconnect(8, "device-1")

        mock_adb.assert_not_called()

        record = self.manager._load_registry()["devices"][0]
        self.assertTrue(record["approved"])
        self.assertFalse(record["manual_disconnect"])


if __name__ == "__main__":
    unittest.main()
