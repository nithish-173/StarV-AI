from pathlib import Path


class ActionVerifier:

    def verify(self, action, result, expected_content=None):
        """Verify an action using its observable postcondition."""

        if not isinstance(result, dict) or not result:
            return {
                "verified": False,
                "reason": "No valid execution result received."
            }

        status = result.get("status")

        if status == "blocked":
            return {
                "verified": False,
                "reason": result.get("reason", "Action was blocked.")
            }

        if status != "success":
            return {
                "verified": False,
                "reason": result.get("message", "Action did not succeed.")
            }

        if action == "create_folder":
            path = result.get("path")

            if path and Path(path).is_dir():
                return self._success("Directory exists.")

            return self._failure("Created directory could not be verified.")

        if action == "create_file":
            path = result.get("path")

            if path and Path(path).is_file():
                return self._success("File exists.")

            return self._failure("Created file could not be verified.")

        if action == "write_file":
            path = result.get("path")
            expected = expected_content

            if not path or expected is None:
                return self._failure(
                    "File path or expected content is unavailable."
                )

            try:
                actual = Path(path).read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                return self._failure(
                    f"Unable to read written file: {exc}"
                )

            if actual == expected:
                return self._success("File content matches expected content.")

            return self._failure("Written file content does not match.")

        if action == "run_python":
            if result.get("return_code") == 0:
                return self._success("Python process exited with code 0.")

            return self._failure("Python process did not exit successfully.")

        if action in {"type_text", "press_key"}:
            return {
                "verified": False,
                "reason": (
                    "Action was executed, but its UI postcondition "
                    "cannot currently be observed."
                ),
                "outcome": "unverified"
            }

        return {
            "verified": False,
            "reason": (
                f"No postcondition verifier is implemented for: {action}"
            ),
            "outcome": "unverified"
        }

    @staticmethod
    def _success(reason):
        return {
            "verified": True,
            "reason": reason,
            "outcome": "verified"
        }

    @staticmethod
    def _failure(reason):
        return {
            "verified": False,
            "reason": reason,
            "outcome": "failed"
        }
