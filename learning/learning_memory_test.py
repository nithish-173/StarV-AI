from pathlib import Path
from tempfile import TemporaryDirectory

from agent.memory_integration import MemoryIntegration
from learning.learning_memory import LearningMemory


TEST_OWNER_ID = 900001
TEST_AGENT_ID = "learning_memory_test_agent"


def main():
    with TemporaryDirectory(
        prefix="personal_ai_learning_memory_test_"
    ) as temp_dir:

        memory_integration = MemoryIntegration(
            memory_dir=Path(temp_dir) / "memory"
        )

        learning_memory = LearningMemory(
            owner_id=TEST_OWNER_ID,
            agent_id=TEST_AGENT_ID,
            memory_integration=memory_integration,
        )

        lesson = learning_memory.record_lesson(
            "Python Variables",
            "Python",
            "T2"
        )

        mastery = learning_memory.record_mastery(
            "Python Variables",
            95
        )

        attempt = learning_memory.record_learning_attempt(
            "Python Variables",
            95,
            True
        )

        learned = learning_memory.get_learned_lessons()

        search_results = learning_memory.search_learned(
            "Python Variables"
        )

        print("Lesson recorded:", bool(lesson))
        print("Mastery recorded:", bool(mastery))
        print("Attempt recorded:", bool(attempt))
        print("Learned lessons:", len(learned))
        print("Search results:", len(search_results))

        checks = [
            bool(lesson),
            bool(mastery),
            bool(attempt),
            len(learned) >= 1,
            len(search_results) >= 1,
        ]

        if all(checks):
            print("\nLearning Memory Test: PASS")
        else:
            raise SystemExit(
                "\nLearning Memory Test: FAIL"
            )


if __name__ == "__main__":
    main()
