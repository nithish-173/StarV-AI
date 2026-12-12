from security.security_manager import SecurityManager
from permissions.permission_manager import PermissionManager
from agent.agent import PersonalAIAgent


class DummyAI:
    def respond(self, *args, **kwargs):
        return ""


def run_test(name, security_key, permission_key, plan):
    security = SecurityManager()
    permissions = PermissionManager()
    agent = PersonalAIAgent(DummyAI(), permissions)

    permissions.allow(permission_key)

    # Security OFF must block the action.
    security.disable(security_key)

    result = agent.execute(plan)

    if isinstance(result, list):
        blocked = (
            bool(result)
            and result[0].get("status") == "blocked"
            and "Security permission denied" in result[0].get("reason", "")
        )

    elif isinstance(result, dict):
        blocked = (
            result.get("allowed") is False
            and "Security permission denied" in result.get("reason", "")
        )

    else:
        blocked = False

    status = "PASS" if blocked else "FAIL"
    print(f"{status} | {name}")

    if not blocked:
        print("  Result:", result)

    return blocked


def main():
    tests = [
        (
            "External Application Access",
            "external_application_access",
            "Chrome",
            [{"step": 1, "action": "open_application", "application": "Chrome"}],
        ),
        (
            "File Access",
            "file_access",
            "Create Files",
            [{"step": 1, "action": "create_file", "name": "SecurityTest.txt"}],
        ),
        (
            "Code Execution",
            "code_execution",
            "Code Execution",
            [{"step": 1, "action": "run_python", "file": "security_test.py"}],
        ),
        (
            "Computer Control",
            "computer_control",
            "Type Text",
            [{"step": 1, "action": "type_text", "text": "security test"}],
        ),
    ]

    passed = 0

    for test in tests:
        if run_test(*test):
            passed += 1

    print()
    print(f"Security tests passed: {passed}/{len(tests)}")

    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
