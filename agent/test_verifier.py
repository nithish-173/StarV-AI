import tempfile
import unittest
from pathlib import Path

from agent.verifier import ActionVerifier


class ActionVerifierTests(unittest.TestCase):

    def setUp(self):
        self.verifier = ActionVerifier()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def verify(self, action, result, expected_content=None):
        return self.verifier.verify(
            action,
            result,
            expected_content=expected_content,
        )

    def test_empty_result_is_not_verified(self):
        result = self.verify("create_file", None)

        self.assertFalse(result["verified"])

    def test_error_result_is_not_verified(self):
        result = self.verify(
            "create_file",
            {"status": "error", "message": "Creation failed"}
        )

        self.assertFalse(result["verified"])

    def test_create_folder_requires_real_directory(self):
        folder = self.root / "created_folder"
        folder.mkdir()

        result = self.verify(
            "create_folder",
            {"status": "success", "path": str(folder)}
        )

        self.assertTrue(result["verified"])

    def test_create_folder_fails_when_directory_missing(self):
        folder = self.root / "missing_folder"

        result = self.verify(
            "create_folder",
            {"status": "success", "path": str(folder)}
        )

        self.assertFalse(result["verified"])

    def test_create_file_requires_real_file(self):
        file_path = self.root / "created.txt"
        file_path.write_text("test", encoding="utf-8")

        result = self.verify(
            "create_file",
            {"status": "success", "path": str(file_path)}
        )

        self.assertTrue(result["verified"])

    def test_write_file_requires_matching_content(self):
        file_path = self.root / "written.txt"
        file_path.write_text("expected content", encoding="utf-8")

        result = self.verify(
            "write_file",
            {
                "status": "success",
                "path": str(file_path),
                "content": "expected content",
            },
            expected_content="expected content",
        )

        self.assertTrue(result["verified"])

    def test_write_file_rejects_mismatched_content(self):
        file_path = self.root / "written.txt"
        file_path.write_text("actual content", encoding="utf-8")

        result = self.verify(
            "write_file",
            {
                "status": "success",
                "path": str(file_path),
                "content": "expected content",
            },
            expected_content="expected content",
        )

        self.assertFalse(result["verified"])

    def test_type_text_is_unverified_without_ui_evidence(self):
        result = self.verify(
            "type_text",
            {"status": "success", "action": "type_text"}
        )

        self.assertFalse(result["verified"])

    def test_press_key_is_unverified_without_ui_evidence(self):
        result = self.verify(
            "press_key",
            {"status": "success", "action": "press_key"}
        )

        self.assertFalse(result["verified"])

    def test_python_execution_requires_zero_return_code(self):
        result = self.verify(
            "run_python",
            {"status": "success", "return_code": 0}
        )

        self.assertTrue(result["verified"])

    def test_python_execution_rejects_nonzero_return_code(self):
        result = self.verify(
            "run_python",
            {"status": "success", "return_code": 1}
        )

        self.assertFalse(result["verified"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

