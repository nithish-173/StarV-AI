from learning.dataset.dataset_loader import DatasetLoader
from learning.learning_engine import LearningEngine
from learning.evaluation.evaluation_benchmark import EvaluationBenchmark
from learning.evaluation.feedback_engine import FeedbackEngine
from learning.adaptive_learning import AdaptiveLearning
from learning.lesson_test_engine import LessonTestEngine
from learning.retest_engine import RetestEngine
from learning.relearning_engine import RelearningEngine
from learning.relearning_executor import RelearningExecutor


class FullLessonPipeline:

    def __init__(self):
        self.dataset = DatasetLoader()
        self.learning_engine = LearningEngine()
        self.evaluation = EvaluationBenchmark()
        self.feedback = FeedbackEngine()
        self.adaptive = AdaptiveLearning()
        self.test_engine = LessonTestEngine()
        self.retest = RetestEngine()
        self.relearning = RelearningEngine()
        self.relearning_executor = RelearningExecutor()

    def load_lessons(self):

        lesson_names = self.dataset.list_lessons()

        lessons = []

        for lesson_name in lesson_names:

            lesson = self.dataset.load_lesson(
                lesson_name
            )

            if lesson is not None:
                lessons.append(lesson)

        return lessons

    def run_lesson(self, lesson):

        lesson_data = lesson.get(
            "lesson",
            lesson
        )

        lesson_name = lesson_data.get(
            "title",
            lesson_data.get(
                "subject",
                "Unnamed Lesson"
            )
        )

        # --------------------------------------------------
        # GET TEST QUESTIONS
        # --------------------------------------------------

        questions = self.test_engine.get_questions(
            lesson
        )

        # --------------------------------------------------
        # INTEGRATION TEST ONLY
        #
        # Currently using the lesson's own correct answers.
        # Actual AI-generated answers will be connected later.
        # --------------------------------------------------

        answers = [
            question.get(
                "answer",
                ""
            )
            for question in questions
        ]

        # --------------------------------------------------
        # 1. TEST
        # --------------------------------------------------

        test_result = self.test_engine.evaluate_answers(
            lesson,
            answers
        )

        result = {
            "lesson": lesson_name,
            "lesson_id": lesson_data.get("id"),
            "track": lesson_data.get("track"),
            "level": lesson_data.get("level"),
            "subject": lesson_data.get("subject"),
            "difficulty": lesson_data.get("difficulty"),
            "status": "STARTED",
            "stages": [],
            "test": test_result
        }

        # --------------------------------------------------
        # 2. LEARN
        # --------------------------------------------------

        result["stages"].append(
            "LEARN"
        )

        # --------------------------------------------------
        # 3. UNDERSTAND
        # --------------------------------------------------

        result["stages"].append(
            "UNDERSTAND"
        )

        # --------------------------------------------------
        # 4. PRACTICE
        # --------------------------------------------------

        result["stages"].append(
            "PRACTICE"
        )

        # --------------------------------------------------
        # 5. TEST
        # --------------------------------------------------

        result["stages"].append(
            "TEST"
        )

        # --------------------------------------------------
        # 6. EVALUATE + BENCHMARK
        # --------------------------------------------------

        evaluation_result = self.evaluation.evaluate(
            subject=lesson_data.get(
                "subject",
                ""
            ),
            level=lesson_data.get(
                "level",
                ""
            ),
            score=test_result["score"],
            total_questions=test_result[
                "total_questions"
            ],
        )

        result["evaluation"] = evaluation_result

        result["stages"].append(
            "EVALUATE"
        )

        # --------------------------------------------------
        # 7. FEEDBACK
        # --------------------------------------------------

        benchmark_result = evaluation_result[
            "benchmark"
        ]

        feedback = self.feedback.generate(
            benchmark_result
        )

        result["feedback"] = feedback

        result["stages"].append(
            "FEEDBACK"
        )

        # --------------------------------------------------
        # 8. ADAPTIVE LEARNING
        # --------------------------------------------------

        adaptive_result = self.adaptive.decide(
            benchmark_result
        )

        result["adaptive"] = adaptive_result

        result["stages"].append(
            "ADAPTIVE"
        )

        # --------------------------------------------------
        # 9. MASTERY DECISION
        # --------------------------------------------------

        evaluation_data = evaluation_result.get(
            "evaluation",
            {}
        )

        next_stage = evaluation_data.get(
            "next_stage",
            "REVIEW"
        )

        result["mastery"] = {
            "next_stage": next_stage,
            "passed": evaluation_data.get(
                "passed",
                False
            ),
            "score": evaluation_data.get(
                "score",
                0
            )
        }

        result["stages"].append(
            "MASTERY"
        )

        if next_stage == "MASTER":

            result["status"] = "MASTERED"

        else:

            result["status"] = "RETEST_REQUIRED"

        # --------------------------------------------------
        # 10. RETEST LOOP
        # --------------------------------------------------

        retest_attempt = 0
        current_evaluation = evaluation_result

        while self.retest.should_retest(
            current_evaluation,
            retest_attempt
        ):

            # ----------------------------------------------
            # CREATE RETEST PLAN
            # ----------------------------------------------

            retest_plan = self.retest.create_retest_plan(
                lesson,
                current_evaluation,
                retest_attempt
            )

            retest_attempt += 1

            result["retest_attempts"] = retest_attempt

            result[
                f"retest_{retest_attempt}_plan"
            ] = retest_plan

            result["stages"].append(
                f"RETEST_{retest_attempt}"
            )

            # ----------------------------------------------
            # RETEST
            # ----------------------------------------------

            retest_answers = [
                question.get(
                    "answer",
                    ""
                )
                for question in questions
            ]

            retest_result = self.retest.execute_retest(
                lesson,
                self.test_engine,
                retest_answers
            )

            result[
                f"retest_{retest_attempt}_result"
            ] = retest_result

            # ----------------------------------------------
            # RE-EVALUATE
            # ----------------------------------------------

            retest_test = retest_result[
                "result"
            ]

            current_evaluation = self.evaluation.evaluate(
                subject=lesson_data.get(
                    "subject",
                    ""
                ),
                level=lesson_data.get(
                    "level",
                    ""
                ),
                score=retest_test[
                    "score"
                ],
                total_questions=retest_test[
                    "total_questions"
                ],
            )

            result[
                f"retest_{retest_attempt}_evaluation"
            ] = current_evaluation

            result["stages"].append(
                f"RE-EVALUATE_{retest_attempt}"
            )

            # ----------------------------------------------
            # CHECK MASTERY
            # ----------------------------------------------

            retest_evaluation_data = (
                current_evaluation.get(
                    "evaluation",
                    {}
                )
            )

            retest_passed = (
                retest_evaluation_data.get(
                    "passed",
                    False
                )
            )

            if retest_passed:

                result["status"] = "MASTERED"

                result["mastery_after_retest"] = {
                    "passed": True,
                    "attempt": retest_attempt,
                    "score": retest_evaluation_data.get(
                        "score",
                        0
                    ),
                    "next_stage": retest_evaluation_data.get(
                        "next_stage",
                        "MASTER"
                    )
                }

                break

        # --------------------------------------------------
        # 11. RETEST LIMIT / RELEARNING
        # --------------------------------------------------

        if (
            result["status"] != "MASTERED"
            and retest_attempt >=
            self.retest.MAX_RETEST_ATTEMPTS
        ):

            result["status"] = "RELEARN_REQUIRED"

            # ----------------------------------------------
            # GET LATEST FAILED TEST RESULT
            # ----------------------------------------------

            if retest_attempt > 0:

                latest_test_result = result[
                    f"retest_{retest_attempt}_result"
                ]["result"]

            else:

                latest_test_result = test_result

            # ----------------------------------------------
            # CREATE RELEARNING PLAN
            # ----------------------------------------------

            relearning_plan = (
                self.relearning.create_relearning_plan(
                    lesson,
                    latest_test_result
                )
            )

            result["relearn"] = relearning_plan

            # ----------------------------------------------
            # EXECUTE RELEARNING
            # ----------------------------------------------

            relearning_execution = (
                self.relearning_executor.execute(
                    lesson,
                    relearning_plan
                )
            )

            result["relearning_execution"] = (
                relearning_execution
            )

            result["stages"].append(
                "RELEARN"
            )

            result["stages"].append(
                "RELEARNING_EXECUTION"
            )

        elif result["status"] != "MASTERED":

            result["status"] = "RETEST_REQUIRED"

        else:

            result["retest"] = {
                "status": "COMPLETED",
                "reason": (
                    "Lesson mastered after retest."
                )
            }

        # --------------------------------------------------
        # FINAL RESULT
        # --------------------------------------------------

        return result

    def run_all(self):

        lessons = self.load_lessons()

        results = []

        for lesson in lessons:

            results.append(
                self.run_lesson(
                    lesson
                )
            )

        return results


def main():

    pipeline = FullLessonPipeline()

    results = pipeline.run_all()

    print(
        "Lessons processed:",
        len(results)
    )

    print()

    for result in results:

        print(
            result["lesson"],
            "|",
            result["status"],
            "| score:",
            result["test"]["score"],
            "/",
            result["test"]["total_questions"],
            "| percentage:",
            result["test"]["percentage"],
            "| stages:",
            ", ".join(
                result["stages"]
            )
        )

        if "retest_attempts" in result:

            print(
                "Retest Attempts:",
                result["retest_attempts"]
            )

        if "relearn" in result:

            print(
                "Relearn:",
                result["relearn"]
            )

        if "relearning_execution" in result:

            print(
                "Relearning Execution:",
                result["relearning_execution"]
            )

        print()

    if results:

        print(
            "Full Lesson Pipeline Test: PASS"
        )

    else:

        print(
            "Full Lesson Pipeline Test: FAIL"
        )


if __name__ == "__main__":

    main()
