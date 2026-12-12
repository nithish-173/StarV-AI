from pathlib import Path
import subprocess
import sys


class CodeExecutor:

    def __init__(self):
        self.project_root = Path(__file__).resolve().parents[1]

    def _safe_path(self, path):

        requested_path = Path(path)

        if requested_path.is_absolute():
            target = requested_path.resolve()
        else:
            target = (
                self.project_root / requested_path
            ).resolve()

        try:
            target.relative_to(self.project_root)
        except ValueError:
            raise PermissionError(
                "Access denied: file is outside Personal-AI project."
            )

        return target

    def run_python(self, path, timeout=10):

        try:
            target = self._safe_path(path)

            if not target.exists():
                return {
                    "status": "error",
                    "action": "run_python",
                    "message": "Python file does not exist."
                }

            if target.suffix.lower() != ".py":
                return {
                    "status": "error",
                    "action": "run_python",
                    "message": "Only Python files are supported."
                }

            result = subprocess.run(
                [
                    sys.executable,
                    str(target)
                ],
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                timeout=timeout
            )

            return {
                "status": (
                    "success"
                    if result.returncode == 0
                    else "error"
                ),
                "action": "run_python",
                "path": str(target),
                "return_code": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr
            }

        except subprocess.TimeoutExpired:

            return {
                "status": "error",
                "action": "run_python",
                "message": (
                    f"Execution timed out after "
                    f"{timeout} seconds."
                )
            }

        except Exception as error:

            return {
                "status": "error",
                "action": "run_python",
                "message": str(error)
            }


if __name__ == "__main__":

    executor = CodeExecutor()

    result = executor.run_python(
        "test_workspace/test.py"
    )

    print("CODE EXECUTOR TEST")
    print("-------------------")
    print(result)