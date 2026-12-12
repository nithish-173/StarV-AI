from agent.manager import Manager


def planner(request):
    return {"request": request, "action": "demo"}


def executor(plan):
    return {"success": True, "message": "Execution completed."}


def verifier(plan, execution_result):
    return {"verified": execution_result.get("success") is True}


def recovery(plan, execution_result, verification_result):
    return {"updated_plan": plan}


def main():
    manager = Manager(
        planner=planner,
        executor=executor,
        verifier=verifier,
        recovery=recovery,
    )

    result = manager.run("Test Manager Loop")

    print("Status:", result.status)
    print("Attempts:", result.attempts)
    print("History:", result.history)

    if result.status != "SUCCESS":
        raise SystemExit(1)

    print("Manager Loop Test: PASS")


if __name__ == "__main__":
    main()
