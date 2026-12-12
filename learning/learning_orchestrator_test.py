from pathlib import Path
from tempfile import TemporaryDirectory

from agent.memory_integration import MemoryIntegration
from learning.learning_orchestrator import LearningOrchestrator


TEST_OWNER_ID = 900002
TEST_AGENT_ID = "learning_orchestrator_test_agent"


def main():
    with TemporaryDirectory(
        prefix="personal_ai_learning_orchestrator_test_"
    ) as temp_dir:

        memory_integration = MemoryIntegration(
            memory_dir=Path(temp_dir) / "memory"
        )

        orchestrator = LearningOrchestrator(
            owner_id=TEST_OWNER_ID,
            agent_id=TEST_AGENT_ID,
            memory_integration=memory_integration,
        )

        result = orchestrator.run_evaluation(
            lesson_name="Python Variables",
            subject="Python",
            level="T2",
            score=92,
            total_questions=100,
            duration_seconds=90,
        )

        print("Lesson:", result["lesson"])
        print("Percentage:", result["benchmark"]["percentage"])
        print("Performance:", result["benchmark"]["performance"])
        print("Passed:", result["passed"])
        print(
            "Next action:",
            result["adaptive_decision"]["next_action"]
        )

        checks = [
            result["lesson"] == "Python Variables",
            result["benchmark"]["percentage"] == 92.0,
            result["passed"] is True,
            result["adaptive_decision"]["next_action"]["action"]
            == "ADVANCE",
        ]

        if all(checks):
            print("\nLearning Orchestrator Test: PASS")
        else:
            raise SystemExit(
                "\nLearning Orchestrator Test: FAIL"
            )


if __name__ == "__main__":
    main()
