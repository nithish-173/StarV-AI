class RelearningEngine:

    def identify_weak_areas(
        self,
        lesson,
        test_result
    ):
        lesson_data = lesson.get(
            "lesson",
            lesson
        )

        concepts = lesson_data.get(
            "concepts",
            []
        )

        details = test_result.get(
            "details",
            []
        )

        weak_areas = []

        for detail in details:

            if not detail.get(
                "correct",
                False
            ):

                question = detail.get(
                    "question",
                    ""
                )

                weak_areas.append({
                    "question": question
                })

        if not weak_areas:

            weak_areas = [
                {
                    "concept": concept.get(
                        "name",
                        ""
                    ),
                    "description": concept.get(
                        "description",
                        ""
                    )
                }
                for concept in concepts
            ]

        return weak_areas

    def create_relearning_plan(
        self,
        lesson,
        test_result
    ):
        lesson_data = lesson.get(
            "lesson",
            lesson
        )

        weak_areas = self.identify_weak_areas(
            lesson,
            test_result
        )

        return {
            "lesson_id": lesson_data.get(
                "id"
            ),
            "lesson": lesson_data.get(
                "title",
                lesson_data.get(
                    "subject",
                    "Unnamed Lesson"
                )
            ),
            "weak_areas": weak_areas,
            "steps": [
                "REVIEW_WEAK_AREAS",
                "UNDERSTAND_AGAIN",
                "PRACTICE_AGAIN",
                "RETEST"
            ],
            "status": "RELEARNING_REQUIRED"
        }