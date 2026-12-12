import json
import tempfile
import unittest
from pathlib import Path

from permissions.permission_manager import PermissionManager


def _permission_process_worker(permission_file, resource):
    manager = PermissionManager.__new__(PermissionManager)
    manager.permission_file = Path(permission_file)
    manager.permissions = {}
    manager.allow(resource)


class PermissionManagerRegressionTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.permission_file = Path(self.temp_dir.name) / "permissions.json"

        self.manager = PermissionManager.__new__(PermissionManager)
        self.manager.permission_file = self.permission_file
        self.manager.permissions = {}

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_permissions(self, permissions):
        self.permission_file.write_text(
            json.dumps(permissions),
            encoding="utf-8",
        )

    def test_missing_file_returns_empty_permissions(self):
        permissions = self.manager._load_permissions()
        self.assertEqual(permissions, {})

    def test_only_actual_boolean_true_grants_permission(self):
        self.write_permissions({
            "Web Research": True,
            "Chrome": True,
        })

        self.assertIs(self.manager.is_allowed("Web Research"), True)
        self.assertIs(self.manager.is_allowed("Chrome"), True)

        invalid_values = {
            "String False": "false",
            "String True": "true",
            "Integer One": 1,
            "None Value": None,
        }

        with self.assertRaises(ValueError):
            self.manager._validate_permissions(invalid_values)

    def test_permission_lookup_is_case_and_whitespace_insensitive(self):
        self.write_permissions({
            "Web Research": True,
        })

        self.assertIs(self.manager.is_allowed(" web research "), True)
        self.assertIs(self.manager.is_allowed("WEB RESEARCH"), True)

    def test_unknown_permission_is_denied(self):
        self.write_permissions({})

        self.assertIs(
            self.manager.is_allowed("Unknown Resource"),
            False,
        )

    def test_dynamic_permission_can_be_allowed(self):
        self.write_permissions({})

        self.manager.allow("Web Research")

        self.assertIs(self.manager.is_allowed("Web Research"), True)

        saved = json.loads(
            self.permission_file.read_text(encoding="utf-8")
        )
        self.assertIs(saved["Web Research"], True)

    def test_dynamic_permission_can_be_denied(self):
        self.write_permissions({
            "Chrome": True,
        })

        self.manager.deny("Chrome")

        self.assertIs(self.manager.is_allowed("Chrome"), False)

        saved = json.loads(
            self.permission_file.read_text(encoding="utf-8")
        )
        self.assertIs(saved["Chrome"], False)

    def test_existing_dynamic_permission_names_are_supported(self):
        self.write_permissions({
            "Web Research": True,
            "Chrome": True,
            "VS Code": True,
        })

        self.assertIs(self.manager.is_allowed("Web Research"), True)
        self.assertIs(self.manager.is_allowed("Chrome"), True)
        self.assertIs(self.manager.is_allowed("VS Code"), True)

    def test_get_permissions_returns_a_defensive_copy(self):
        self.write_permissions({
            "Web Research": True,
        })

        returned_permissions = self.manager.get_permissions()
        returned_permissions["Web Research"] = True
        returned_permissions["Chrome"] = True

        self.assertIs(self.manager.permissions["Web Research"], True)
        self.assertNotIn("Chrome", self.manager.permissions)

    def test_malformed_json_does_not_overwrite_existing_file(self):
        original_content = '{"Web Research": true,, invalid}'
        self.permission_file.write_text(
            original_content,
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):
            self.manager._load_permissions()

        self.assertEqual(
            self.permission_file.read_text(encoding="utf-8"),
            original_content,
        )

    def test_non_dictionary_json_permissions_are_rejected(self):
        self.permission_file.write_text(
            json.dumps(["Web Research", True]),
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):
            self.manager._load_permissions()

    def test_blank_permission_names_are_rejected(self):
        self.permission_file.write_text(
            '{"": true}',
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):
            self.manager._load_permissions()


    def test_concurrent_process_updates_preserve_all_permissions(self):
        import multiprocessing

        context = multiprocessing.get_context("spawn")

        resources = ["Process Permission A", "Process Permission B"]

        processes = [
            context.Process(
                target=_permission_process_worker,
                args=(str(self.permission_file), resource),
            )
            for resource in resources
        ]

        for process in processes:
            process.start()

        for process in processes:
            process.join(timeout=15)

        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
                self.fail("Permission update process timed out.")

            self.assertEqual(
                process.exitcode,
                0,
                "Permission update process failed.",
            )

        saved = json.loads(
            self.permission_file.read_text(encoding="utf-8")
        )

        for resource in resources:
            self.assertIs(saved[resource], True)


    def test_multiple_instances_preserve_each_others_updates(self):
        first_manager = self.manager

        second_manager = PermissionManager.__new__(PermissionManager)
        second_manager.permission_file = self.permission_file
        second_manager.permissions = {}

        first_manager.allow("Web Research")
        second_manager.allow("Chrome")

        saved = json.loads(
            self.permission_file.read_text(encoding="utf-8")
        )

        self.assertIs(saved["Web Research"], True)
        self.assertIs(saved["Chrome"], True)

        self.assertIs(first_manager.is_allowed("Web Research"), True)
        self.assertIs(second_manager.is_allowed("Chrome"), True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
