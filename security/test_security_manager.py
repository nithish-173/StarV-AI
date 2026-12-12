import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from security.security_manager import SecurityManager


class SecurityManagerRegressionTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.security_file = Path(self.temp_dir.name) / "security_settings.json"

        self.manager = SecurityManager.__new__(SecurityManager)
        self.manager.security_file = self.security_file
        self.manager.lock_file = self.security_file.with_name(
            self.security_file.name + ".lock"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_settings(self, settings):
        self.security_file.write_text(
            json.dumps(settings),
            encoding="utf-8",
        )

    def test_missing_file_uses_safe_defaults(self):
        settings = self.manager._load()

        self.assertEqual(settings, SecurityManager.DEFAULT_SETTINGS)
        self.assertTrue(self.security_file.exists())

    def test_only_actual_boolean_true_enables_permission(self):
        self.write_settings({
            "computer_control": True,
            "file_access": False,
            "code_execution": False,
            "external_application_access": False,
            "build_approval_required": True,
        })

        self.assertIs(self.manager.is_enabled("computer_control"), True)
        self.assertIs(self.manager.is_enabled("file_access"), False)
        self.assertIs(self.manager.is_enabled("code_execution"), False)
        self.assertIs(self.manager.is_enabled("external_application_access"), False)


    def test_concurrent_process_updates_preserve_both_changes(self):
        self.manager._load()

        worker_code = (
            "import sys; "
            "from pathlib import Path; "
            "from security.security_manager import SecurityManager; "
            "p = Path(sys.argv[1]); "
            "m = SecurityManager.__new__(SecurityManager); "
            "m.security_file = p; "
            "m.lock_file = p.with_name(p.name + '.lock'); "
            "m.settings = m._load(); "
            "m.enable(sys.argv[2])"
        )

        processes = [
            subprocess.Popen(
                [sys.executable, "-c", worker_code,
                 str(self.security_file), key],
                cwd=str(Path.cwd()),
            )
            for key in ("computer_control", "file_access")
        ]

        for process in processes:
            self.assertEqual(process.wait(timeout=20), 0)

        final_settings = self.manager.get_settings()
        self.assertIs(final_settings["computer_control"], True)
        self.assertIs(final_settings["file_access"], True)

    def test_unknown_security_key_is_disabled(self):
        self.assertIs(
            self.manager.is_enabled("unknown_permission"),
            False,
        )

    def test_enable_rejects_unknown_security_key(self):
        with self.assertRaises(ValueError):
            self.manager.enable("unknown_permission")

    def test_disable_rejects_unknown_security_key(self):
        with self.assertRaises(ValueError):
            self.manager.disable("unknown_permission")

    def test_enable_and_disable_preserve_valid_settings(self):
        self.manager._load()

        self.manager.enable("file_access")
        self.assertIs(self.manager.is_enabled("file_access"), True)

        self.manager.disable("file_access")
        self.assertIs(self.manager.is_enabled("file_access"), False)

        saved = json.loads(
            self.security_file.read_text(encoding="utf-8")
        )
        self.assertIs(saved["file_access"], False)

    def test_get_settings_returns_a_defensive_copy(self):
        self.write_settings({
            "file_access": True,
        })

        returned_settings = self.manager.get_settings()
        returned_settings["file_access"] = False
        returned_settings["computer_control"] = True

        actual_settings = self.manager.get_settings()

        self.assertIs(actual_settings["file_access"], True)
        self.assertIs(actual_settings["computer_control"], False)

    def test_malformed_json_does_not_overwrite_existing_file(self):
        original_content = '{"file_access": true,, invalid}'
        self.security_file.write_text(
            original_content,
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):
            self.manager._load()

        self.assertEqual(
            self.security_file.read_text(encoding="utf-8"),
            original_content,
        )

    def test_invalid_boolean_values_in_json_are_rejected(self):
        self.write_settings({
            "computer_control": 1,
            "file_access": "false",
            "code_execution": False,
            "external_application_access": False,
            "build_approval_required": True,
        })

        with self.assertRaises(ValueError):
            self.manager._load()

    def test_non_dictionary_json_configuration_is_rejected(self):
        self.security_file.write_text(
            json.dumps(["file_access", True]),
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):
            self.manager._load()

    def test_separate_instances_read_latest_settings(self):
        self.manager._load()

        second_manager = SecurityManager.__new__(SecurityManager)
        second_manager.security_file = self.security_file
        second_manager.lock_file = self.manager.lock_file
        second_manager.settings = second_manager._load()

        self.manager.enable("computer_control")

        self.assertIs(
            second_manager.is_enabled("computer_control"),
            True,
        )

    def test_separate_instance_updates_do_not_overwrite_each_other(self):
        self.manager._load()

        second_manager = SecurityManager.__new__(SecurityManager)
        second_manager.security_file = self.security_file
        second_manager.lock_file = self.manager.lock_file
        second_manager.settings = second_manager._load()

        self.manager.enable("computer_control")
        second_manager.enable("file_access")

        final_settings = self.manager.get_settings()

        self.assertIs(final_settings["computer_control"], True)
        self.assertIs(final_settings["file_access"], True)

    def test_invalid_utf8_does_not_overwrite_configuration(self):
        original_content = b"\xff\xfe\xfa"
        self.security_file.write_bytes(original_content)

        with self.assertRaises(ValueError):
            self.manager._load()

        self.assertEqual(
            self.security_file.read_bytes(),
            original_content,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

