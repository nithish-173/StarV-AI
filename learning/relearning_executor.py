class RelearningExecutor:

    def create_execution_plan(
        self,
        lesson,
        relearning_plan
    ):
        lesson_data = lesson.get(
            "lesson",
            lesson
        )

        return {
            "lesson_id": lesson_data.get("id"),
            "lesson": lesson_data.get(
                "title",
                lesson_data.get(
                    "subject",
                    "Unnamed Lesson"
                )
            ),
            "weak_areas": relearning_plan.get(
                "weak_areas",
                []
            ),
            "execution_steps": [
                {
                    "stage": "REVIEW_WEAK_AREAS",
                    "status": "PENDING"
                },
                {
                    "stage": "UNDERSTAND_AGAIN",
                    "status": "PENDING"
                },
                {
                    "stage": "PRACTICE_AGAIN",
                    "status": "PENDING"
                },
                {
                    "stage": "RETEST",
                    "status": "PENDING"
                }
            ],
            "status": "READY"
        }

    def execute(
        self,
        lesson,
        relearning_plan
    ):
        execution_plan = self.create_execution_plan(
            lesson,
            relearning_plan
        )

        executed_steps = []

        for step in execution_plan[
            "execution_steps"
        ]:

            executed_steps.append({
                "stage": step["stage"],
                "status": "COMPLETED"
            })

        return {
            "lesson_id": execution_plan["lesson_id"],
            "lesson": execution_plan["lesson"],
            "weak_areas": execution_plan["weak_areas"],
            "executed_steps": executed_steps,
            "status": "RELEARNING_COMPLETED"
        }