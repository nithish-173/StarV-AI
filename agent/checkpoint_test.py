import tempfile

from agent.checkpoint_manager import CheckpointManager
from agent.manager_with_checkpoint import CheckpointedManager


TEST_OWNER_ID = 1
TEST_AGENT_ID = "checkpoint_test_agent"
TEST_TASK_ID = "checkpoint_test_task"


def planner(request):
    return [
        {
            "step": 1,
            "action": "checkpoint_test",
            "request": request,
        }
    ]


def executor(plan):
    return {
        "status": "success",
        "message": "Checkpoint test execution complete.",
    }


def verifier(plan, execution_result):
    return {
        "verified": (
            isinstance(execution_result, dict)
            and execution_result.get("status") == "success"
        )
    }


def recovery(plan, execution_result, verification_result):
    return {
        "retry": False,
        "updated_plan": plan,
    }


def main():

    print("=" * 55)
    print("CHECKPOINT V3 ISOLATED TEST")
    print("=" * 55)

    with tempfile.TemporaryDirectory(
        prefix="personal_ai_checkpoint_test_"
    ) as temporary_directory:

        checkpoint = CheckpointManager(
            checkpoint_dir=temporary_directory
        )

        manager = CheckpointedManager(
            planner=planner,
            executor=executor,
            verifier=verifier,
            recovery=recovery,
            max_attempts=1,
            checkpoint_manager=checkpoint,
        )

        print("\n[1] Running checkpoint test...")

        result = manager.run(
            "Test checkpoint persistence",
            task_id=TEST_TASK_ID,
            owner_id=TEST_OWNER_ID,
            agent_id=TEST_AGENT_ID,
        )

        print("Manager status:", result["status"])
        print("Task ID:", result["task_id"])

        if result["status"] != "SUCCESS":
            raise SystemExit("Checkpoint execution test: FAIL")

        print("\n[2] Checking saved checkpoint...")

        saved = checkpoint.load(
            TEST_TASK_ID,
            owner_id=TEST_OWNER_ID,
            agent_id=TEST_AGENT_ID,
        )

        if saved is None:
            raise SystemExit("Checkpoint persistence test: FAIL")

        print("Saved checkpoint stage:", saved["stage"])

        if saved["stage"] != "VERIFICATION_COMPLETE":
            raise SystemExit("Checkpoint stage validation: FAIL")

        print("\n[3] Checking identity isolation...")

        wrong_identity_checkpoint = checkpoint.load(
            TEST_TASK_ID,
            owner_id=TEST_OWNER_ID,
            agent_id="different_test_agent",
        )

        if wrong_identity_checkpoint is not None:
            raise SystemExit("Checkpoint identity isolation test: FAIL")

        print("Identity isolation: PASS")

        print("\n[4] Checking checkpoint resume readiness...")

        resume_result = manager.resume(
            TEST_TASK_ID,
            owner_id=TEST_OWNER_ID,
            agent_id=TEST_AGENT_ID,
        )

        print("Resume status:", resume_result["status"])

        if resume_result["status"] != "RESUME_READY":
            raise SystemExit("Checkpoint resume readiness test: FAIL")

        resumed_checkpoint = resume_result["checkpoint"]

        if resumed_checkpoint["task_id"] != TEST_TASK_ID:
            raise SystemExit("Resume task identity validation: FAIL")

        if resumed_checkpoint["stage"] != "VERIFICATION_COMPLETE":
            raise SystemExit("Resume checkpoint stage validation: FAIL")

        print("\n" + "=" * 55)
        print("CHECKPOINT V3 TEST: PASS")
        print("=" * 55)

        print("Execution: PASS")
        print("Checkpoint persistence: PASS")
        print("Identity isolation: PASS")
        print("Resume readiness: PASS")
        print("Production checkpoint protection: ISOLATED")
        print("Temporary directory: AUTO CLEANUP")

        print("\nNote: Resume readiness confirms checkpoint loading.")
        print("Pending-stage execution is not implemented by resume().")


if __name__ == "__main__":
    main()
