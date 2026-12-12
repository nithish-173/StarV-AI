from pathlib import Path
from tempfile import TemporaryDirectory

from agent.memory_integration import MemoryIntegration
from learning.lesson_runner import LessonRunner


TEST_OWNER_ID = 900005
TEST_AGENT_ID = "lesson_runner_test_agent"


def main():
    with TemporaryDirectory(
        prefix="personal_ai_lesson_runner_test_"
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

        print("Lessons loaded:", len(lessons))

        if not lessons:
            print("Lesson Runner Test: FAIL")
            return

        first_lesson = lessons[0]

        if not isinstance(first_lesson, dict):
            print("Lesson Runner Test: FAIL")
            return

        lesson_name = first_lesson.get("name")

        if not lesson_name:
            print("Lesson Runner Test: FAIL")
            return

        result = runner.run_lesson_test(
            lesson_name=lesson_name,
            subject="Python",
            level="T2",
            score=9,
            total_questions=10,
        )

        if result.get("status") != "COMPLETED":
            print("Lesson Runner Test: FAIL")
            return

        print("Lesson Runner Test: PASS")


if __name__ == "__main__":
    main()
