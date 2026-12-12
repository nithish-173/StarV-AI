from agent.manager_with_recovery import RecoveryManager


class IntentionalFailureExecutor:
    def __init__(self):
        self.attempts = 0

    def __call__(self, plan):
        self.attempts += 1

        if self.attempts == 1:
            return {
                "status": "error",
                "message": "Intentional test failure",
            }

        return {
            "status": "success",
            "message": "Recovered successfully",
        }


def planner(request):
    return {
        "request": request,
        "action": "recovery_test",
    }


def verifier(plan, execution_result):
    return {
        "verified": execution_result.get("status") == "success"
    }


def main():
    executor = IntentionalFailureExecutor()

    manager = RecoveryManager(
        planner=planner,
        executor=executor,
        verifier=verifier,
        max_attempts=3,
    )

    result = manager.run("Test recovery and retry")

    print("Manager status:", result.status)
    print("Attempts:", result.attempts)
    print("History:")

    for item in result.history:
        print(" ", item)

    print("Final execution:", result.execution_result)
    print("Final verification:", result.verification_result)
    print("Recovery:", result.recovery_result)

    recovery_used = any(
        item.get("stage") == "RECOVERY"
        for item in result.history
    )

    success = (
        result.status == "SUCCESS"
        and result.attempts == 2
        and recovery_used
        and result.verification_result.get("verified") is True
    )

    if not success:
        raise SystemExit("Recovery → Retry Test: FAIL")

    print("Recovery → Retry Test: PASS")


if __name__ == "__main__":
    main()
