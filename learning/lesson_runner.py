from learning.dataset.dataset_loader import DatasetLoader
from learning.learning_orchestrator import LearningOrchestrator


class LessonRunner:
    """
    Bridge between lesson datasets and the Personal-AI learning system.

    Responsibilities:
    - Discover available lessons
    - Load and normalize lesson information
    - Run a lesson evaluation through LearningOrchestrator
    """

    def __init__(
        self,
        owner_id,
        agent_id,
        memory_integration=None,
    ):
        self.dataset = DatasetLoader()

        self.orchestrator = LearningOrchestrator(
            owner_id=owner_id,
            agent_id=agent_id,
            memory_integration=memory_integration,
        )

    def load_lessons(self):
        """
        Load all available lesson files.

        Returns:
            list[dict]: Normalized lesson information.
        """

        lessons = []

        for filename in self.dataset.list_lessons():
            data = self.dataset.load_lesson(filename)

            lesson = data.get("lesson", {})

            if not lesson:
                continue

            lessons.append({
                "id": lesson.get("id"),
                "name": lesson.get(
                    "name",
                    lesson.get("title", filename)
                ),
                "title": lesson.get("title"),
                "track": lesson.get("track"),
                "level": lesson.get("level"),
                "subject": lesson.get("subject"),
                "difficulty": lesson.get("difficulty"),
                "filename": filename,
                "lesson": lesson,
            })

        return lessons

    def run_lesson_test(
        self,
        lesson_name,
        subject,
        level,
        score,
        total_questions,
        duration_seconds=None,
    ):
        """
        Evaluate a completed lesson test.

        The actual evaluation is delegated to LearningOrchestrator.
        """

        result = self.orchestrator.run_evaluation(
            lesson_name=lesson_name,
            subject=subject,
            level=level,
            score=score,
            total_questions=total_questions,
            duration_seconds=duration_seconds,
        )

        return {
            "status": "COMPLETED",
            "lesson": lesson_name,
            "subject": subject,
            "level": level,
            "score": score,
            "total_questions": total_questions,
            "evaluation": result,
        }


if __name__ == "__main__":
    # Standalone mode is for lesson discovery only.
    # Evaluation requires a verified owner_id and agent_id
    # from an authenticated application workflow.

    dataset = DatasetLoader()

    print("=== STARV LESSON RUNNER ===")

    lessons = []

    for filename in dataset.list_lessons():
        data = dataset.load_lesson(filename)
        lesson = data.get("lesson", {})

        if not lesson:
            continue

        lessons.append({
            "id": lesson.get("id"),
            "name": lesson.get(
                "name",
                lesson.get("title", filename)
            ),
            "level": lesson.get("level"),
        })

    print("\nAvailable Lessons:")

    for lesson in lessons:
        print(
            f"- {lesson['id']} | "
            f"{lesson['name']} | "
            f"{lesson['level']}"
        )

    print(
        "\nEvaluation requires an authenticated "
        "owner_id and validated agent_id."
    )

    print("\nLESSON DISCOVERY: COMPLETED")
