from pathlib import Path
from tempfile import TemporaryDirectory

from agent.memory_integration import MemoryIntegration
from learning.lesson_runner import LessonRunner


class AllLessonsRunner:

    def __init__(
        self,
        owner_id,
        agent_id,
        memory_integration=None,
    ):
        if (
            not isinstance(owner_id, int)
            or isinstance(owner_id, bool)
            or owner_id <= 0
        ):
            raise ValueError("A valid owner_id is required.")

        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("A valid agent_id is required.")

        self.runner = LessonRunner(
            owner_id=owner_id,
            agent_id=agent_id.strip(),
            memory_integration=memory_integration,
        )

    def run_all(self):
        lessons = self.runner.load_lessons()

        results = []

        for lesson in lessons:
            lesson_name = lesson.get("name")

            if not lesson_name:
                continue

            result = self.runner.run_lesson_test(
                lesson_name=lesson_name,
                subject="Computer Fundamentals",
                level="T0",
                score=9,
                total_questions=10,
            )

            results.append(result)

        return results


def main():
    # Standalone execution is a synthetic test.
    # Never connect it to production memory.
    with TemporaryDirectory(
        prefix="personal_ai_all_lessons_test_"
    ) as temp_dir:

        memory_integration = MemoryIntegration(
            memory_dir=Path(temp_dir) / "memory"
        )

        runner = AllLessonsRunner(
            owner_id=900006,
            agent_id="all_lessons_runner_test_agent",
            memory_integration=memory_integration,
        )

        results = runner.run_all()

        print("Total lessons processed:", len(results))

        completed = sum(
            1 for result in results
            if result.get("status") == "COMPLETED"
        )

        print("Completed:", completed)

        if completed == len(results) and len(results) > 0:
            print("All Lessons Runner: PASS")
        else:
            print("All Lessons Runner: FAIL")


if __name__ == "__main__":
    main()
