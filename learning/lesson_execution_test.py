from pathlib import Path
from tempfile import TemporaryDirectory

from agent.memory_integration import MemoryIntegration
from learning.lesson_runner import LessonRunner


TEST_OWNER_ID = 900004
TEST_AGENT_ID = "lesson_execution_test_agent"


def main():
    with TemporaryDirectory(
        prefix="personal_ai_lesson_execution_test_"
    ) as temp_dir:

        memory_integration = MemoryIntegration(
            memory_dir=Path(temp_dir) / "memory"
        )

        runner = LessonRunner(
            owner_id=TEST_OWNER_ID,
            agent_id=TEST_AGENT_ID,
            memory_integration=memory_integration,
        )

        lessons = runner.load_lessons()

        if not lessons:
            print("Lesson Execution Test: FAIL")
            return

        lesson = lessons[0]
        lesson_name = lesson.get("name")

        if not lesson_name:
            print("Lesson Execution Test: FAIL")
            return

        result = runner.run_lesson_test(
            lesson_name=lesson_name,
            subject="Computer Fundamentals",
            level="T0",
            score=9,
            total_questions=10,
        )

        if result.get("status") != "COMPLETED":
            print("Lesson Execution Test: FAIL")
            return

        evaluation = result.get("result", {})
        print("Lesson:", lesson_name)
        print("Lesson Execution Test: PASS")


if __name__ == "__main__":
    main()
