from agent.manager_integrated import AgentManager


class DummyAI:
    def respond(self, *args, **kwargs):
        return ""


def main():
    manager = AgentManager(
        ai=DummyAI(),
        max_attempts=1,
    )

    result = manager.run("manager integration test")

    print("Manager status:", result.status)
    print("Attempts:", result.attempts)
    print("History stages:", [
        item.get("stage") for item in result.history
    ])

    if not result.history:
        raise SystemExit("FAIL: Manager history is empty.")

    stages = [item.get("stage") for item in result.history]

    if "PLANNING" not in stages:
        raise SystemExit("FAIL: Planning stage did not run.")

    if "EXECUTION" not in stages:
        raise SystemExit("FAIL: Execution stage did not run.")

    if "VERIFICATION" not in stages:
        raise SystemExit("FAIL: Verification stage did not run.")

    print("Manager → Agent Integration Test: PASS")


if __name__ == "__main__":
    main()
