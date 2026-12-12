from pathlib import Path
from tempfile import TemporaryDirectory

from agent.manager_memory import MemoryAwareManager
from agent.checkpoint_manager import CheckpointManager
from agent.memory_integration import MemoryIntegration


TEST_OWNER_ID = 900002
TEST_AGENT_ID = "manager_memory_test_agent"
TEST_TASK_ID = "task_manager_memory_test_1"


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
        "message": "Test execution completed",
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
        prefix="personal_ai_checkpoint_test_"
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

        result = manager.run(
            "Test memory-aware manager",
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

        if (
            summary.get("working", 0) >= 1
            and summary.get("episodic", 0) >= 1
            and summary.get("procedural", 0) >= 1
        ):
            print("\nMemory-Aware Manager Test: PASS")
        else:
            raise SystemExit(
                "\nMemory-Aware Manager Test: FAIL"
            )


def test_manager_memory_flow():
    """Pytest entry point for the isolated manager-memory integration check."""
    main()


if __name__ == "__main__":
    main()
