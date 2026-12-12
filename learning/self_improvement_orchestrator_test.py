from pathlib import Path
from tempfile import TemporaryDirectory

from agent.memory_integration import MemoryIntegration
from learning.self_improvement_orchestrator import (
    SelfImprovementOrchestrator,
)


TEST_OWNER_ID = 900003
TEST_AGENT_ID = "self_improvement_orchestrator_test_agent"


def main():
    with TemporaryDirectory(
        prefix="personal_ai_self_improvement_test_"
    ) as temp_dir:

        memory_integration = MemoryIntegration(
            memory_dir=Path(temp_dir) / "memory"
        )

        engine = SelfImprovementOrchestrator(
            owner_id=TEST_OWNER_ID,
            agent_id=TEST_AGENT_ID,
            memory_integration=memory_integration,
        )

        benchmark = {
            "percentage": 92.0,
            "performance": "excellent",
        }

        result = engine.process_result(
            task="Python Variables Test",
            success=True,
            score=92,
            benchmark_result=benchmark,
        )

        performance = result["performance"]

        print("Task:", result["result"]["task"])
        print("Score:", result["result"]["score"])
        print("Feedback:", result["feedback"])
        print("Performance:", performance)
        print("Suggestions:", result["suggestions"])

        checks = [
            result["result"]["task"] == "Python Variables Test",
            result["result"]["success"] is True,
            result["result"]["score"] == 92,
            result["feedback"]["recommended_action"] == "ADVANCE",
            performance["total"] >= 1,
            performance["successful"] >= 1,
        ]

        if all(checks):
            print("\nSelf-Improvement Orchestrator Test: PASS")
        else:
            raise SystemExit(
                "\nSelf-Improvement Orchestrator Test: FAIL"
            )


if __name__ == "__main__":
    main()
