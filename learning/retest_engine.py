class RetestEngine:

    # Maximum number of retest attempts
    MAX_RETEST_ATTEMPTS = 2

    def should_retest(
        self,
        evaluation_result,
        attempt=0
    ):

        evaluation = evaluation_result.get(
            "evaluation",
            {}
        )

        passed = evaluation.get(
            "passed",
            False
        )

        next_stage = evaluation.get(
            "next_stage",
            ""
        )

        # Already passed
        if passed:
            return False

        # Maximum retest attempts reached
        if attempt >= self.MAX_RETEST_ATTEMPTS:
            return False

        # Failed but eligible for retest
        return next_stage in {
            "CORRECT",
            "REVIEW",
            "RETEST",
            "RELEARN"
        }

    def get_retest_action(
        self,
        evaluation_result,
        attempt=0
    ):

        evaluation = evaluation_result.get(
            "evaluation",
            {}
        )

        passed = evaluation.get(
            "passed",
            False
        )

        next_stage = evaluation.get(
            "next_stage",
            ""
        )

        # Already passed
        if passed:

            return {
                "action": "MASTER",
                "reason": "Lesson passed successfully."
            }

        # Maximum attempts reached
        if attempt >= self.MAX_RETEST_ATTEMPTS:

            return {
                "action": "RELEARN",
                "reason": (
                    "Maximum retest attempts reached. "
                    "Lesson requires relearning."
                )
            }

        # Relearning required
        if next_stage == "RELEARN":

            return {
                "action": "RELEARN_AND_RETEST",
                "reason": (
                    "Lesson requires relearning "
                    "before another retest."
                )
            }

        # Review / correction required
        if next_stage in {
            "CORRECT",
            "REVIEW",
            "RETEST"
        }:

            return {
                "action": "REVIEW_AND_RETEST",
                "reason": (
                    "Additional review is required "
                    "before retest."
                )
            }

        # Unknown situation
        return {
            "action": "STOP",
            "reason": (
                "Retest is not currently recommended."
            )
        }

    def create_retest_plan(
        self,
        lesson,
        evaluation_result,
        attempt=0
    ):

        lesson_data = lesson.get(
            "lesson",
            lesson
        )

        action = self.get_retest_action(
            evaluation_result,
            attempt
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
            "attempt": attempt + 1,
            "max_attempts": self.MAX_RETEST_ATTEMPTS,
            "action": action["action"],
            "reason": action["reason"],
            "status": "READY_FOR_RETEST"
        }

    def execute_retest(
        self,
        lesson,
        test_engine,
        answers
    ):

        result = test_engine.evaluate_answers(
            lesson,
            answers
        )

        return {
            "status": "RETEST_COMPLETED",
            "result": result
        }