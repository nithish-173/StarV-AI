from pathlib import Path
import shutil

from agent.manager_integrated import AgentManager
from security.security_manager import SecurityManager
from permissions.permission_manager import PermissionManager


TEST_FOLDER = "ManagerIntegrationTestTemp"


def main():
    security = SecurityManager()
    permissions = PermissionManager()

    security.enable("file_access")
    permissions.allow("Create Folders")

    agent_manager = AgentManager(
        ai=None,
        permissions=permissions,
        max_attempts=1,
    )

    project_root = Path(__file__).resolve().parent.parent
    test_folder = project_root / TEST_FOLDER

    # The existing create_folder action expects a "path" field.
    agent_manager.manager.planner = lambda request: [
        {
            "step": 1,
            "action": "create_folder",
            "path": str(test_folder),
        }
    ]

    try:
        result = agent_manager.run(
            "Create the manager integration test folder"
        )

        print("Manager status:", result.status)
        print("Attempts:", result.attempts)
        print("History stages:", [
            item.get("stage") for item in result.history
        ])
        print("Verification:", result.verification_result)
        print("Error:", result.error)

        success = (
            result.status == "SUCCESS"
            and result.attempts == 1
            and test_folder.exists()
        )

        if not success:
            raise SystemExit("Manager real-agent test: FAIL")

        print("Manager → Real Agent Test: PASS")

    finally:
        if test_folder.exists():
            shutil.rmtree(test_folder)


if __name__ == "__main__":
    main()