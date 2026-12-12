import sys
from pathlib import Path

# Add Personal-AI project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.code_executor import CodeExecutor


class TaskRunner:

    def __init__(self):
        self.code_executor = CodeExecutor()

    def run_python_task(self, path):

        result = self.code_executor.run_python(path)

        if result.get("status") == "success":

            return {
                "status": "success",
                "path": result.get("path"),
                "output": result.get("stdout", ""),
                "error": "",
                "return_code": result.get(
                    "return_code",
                    0
                )
            }

        return {
            "status": "failed",
            "path": result.get("path"),
            "output": result.get(
                "stdout",
                ""
            ),
            "error": result.get(
                "stderr",
                result.get(
                    "message",
                    "Unknown execution error."
                )
            ),
            "return_code": result.get(
                "return_code",
                -1
            )
        }


if __name__ == "__main__":

    runner = TaskRunner()

    result = runner.run_python_task(
        "test_workspace/test.py"
    )

    print("TASK RUNNER TEST")
    print("-----------------")
    print(result)