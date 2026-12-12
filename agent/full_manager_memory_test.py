from pathlib import Path
from tempfile import TemporaryDirectory

from agent.manager_memory import MemoryAwareManager
from agent.checkpoint_manager import CheckpointManager
from agent.memory_integration import MemoryIntegration


TEST_OWNER_ID = 900001
TEST_AGENT_ID = "full_manager_memory_test_agent"
TEST_TASK_ID = "task_full_manager_memory_test_1"


def planner(request):
    return [
        {
            "step": 1,
            "action": "test",
            "request": request,
        }
    ]


def executor(plan):
    return {
        "status": "SUCCESS",
        "message": "Execution completed successfully",
    }


def verifier(plan, result):
    return {
        "verified": True,
    }


def recovery(plan, execution_result, verification_result):
    return {
        "retry": False,
        "updated_plan": plan,
    }


def main():
    with TemporaryDirectory(
        prefix="personal_ai_full_manager_test_"
    ) as temp_dir:

        test_root = Path(temp_dir)

        checkpoint_manager = CheckpointManager(
            checkpoint_dir=test_root / "checkpoints"
        )

        memory_integration = MemoryIntegration(
            memory_dir=test_root / "memory"
        )

        manager = MemoryAwareManager(
            planner=planner,
            executor=executor,
            verifier=verifier,
            recovery=recovery,
            checkpoint_manager=checkpoint_manager,
            memory_integration=memory_integration,
        )

        request = "Test complete manager memory recovery flow"

        result = manager.run(
            request,
            task_id=TEST_TASK_ID,
            owner_id=TEST_OWNER_ID,
            agent_id=TEST_AGENT_ID,
        )

        summary = manager.memory_summary(
            owner_id=TEST_OWNER_ID,
            agent_id=TEST_AGENT_ID,
        )

        print("Manager result:", result)
        print("Memory summary:", summary)

        checks = [
            summary.get("working", 0) >= 1,
            summary.get("episodic", 0) >= 1,
            summary.get("procedural", 0) >= 1,
        ]

        if all(checks):
            print("\nFull Manager + Memory Integration: PASS")
        else:
            raise SystemExit(
                "\nFull Manager + Memory Integration: FAIL"
            )


def test_full_manager_memory_recovery_flow():
    """Pytest entry point for the isolated full manager-memory flow."""
    main()


if __name__ == "__main__":
    main()
