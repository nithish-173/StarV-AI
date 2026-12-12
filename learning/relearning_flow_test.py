from learning.dataset.dataset_loader import DatasetLoader
from learning.lesson_test_engine import LessonTestEngine
from learning.evaluation.evaluation_benchmark import EvaluationBenchmark
from learning.retest_engine import RetestEngine
from learning.relearning_engine import RelearningEngine


def main():

    dataset = DatasetLoader()
    test_engine = LessonTestEngine()
    evaluation = EvaluationBenchmark()
    retest = RetestEngine()
    relearning = RelearningEngine()

    # -----------------------------------------
    # LOAD FIRST LESSON
    # -----------------------------------------

    lesson_name = dataset.list_lessons()[0]

    lesson = dataset.load_lesson(
        lesson_name
    )

    lesson_data = lesson.get(
        "lesson",
        lesson
    )

    questions = test_engine.get_questions(
        lesson
    )

    print(
        "Lesson:",
        lesson_data.get("title")
    )

    # -----------------------------------------
    # FIRST TEST — INTENTIONALLY WRONG
    # -----------------------------------------

    wrong_answers = [
        "wrong",
        "wrong",
        "wrong",
        "wrong",
        "wrong"
    ]

    first_test = test_engine.evaluate_answers(
        lesson,
        wrong_answers
    )

    print(
        "First Test:",
        first_test["score"],
        "/",
        first_test["total_questions"],
        "|",
        first_test["percentage"],
        "%"
    )

    current_evaluation = evaluation.evaluate(
        subject=lesson_data.get("subject", ""),
        level=lesson_data.get("level", ""),
        score=first_test["score"],
        total_questions=first_test["total_questions"]
    )

    # -----------------------------------------
    # RETEST 1 — WRONG AGAIN
    # -----------------------------------------

    attempt = 0

    while retest.should_retest(
        current_evaluation,
        attempt
    ):

        print(
            "Retest:",
            attempt + 1
        )

        attempt += 1

        retest_result = retest.execute_retest(
            lesson,
            test_engine,
            wrong_answers
        )

        retest_test = retest_result["result"]

        current_evaluation = evaluation.evaluate(
            subject=lesson_data.get("subject", ""),
            level=lesson_data.get("level", ""),
            score=retest_test["score"],
            total_questions=retest_test["total_questions"]
        )

        print(
            "Retest Score:",
            retest_test["score"],
            "/",
            retest_test["total_questions"],
            "|",
            retest_test["percentage"],
            "%"
        )

    # -----------------------------------------
    # RELEARNING
    # -----------------------------------------

    if (
        not current_evaluation["evaluation"]["passed"]
        and attempt >= retest.MAX_RETEST_ATTEMPTS
    ):

        print()
        print(
            "Maximum retest attempts reached."
        )

        relearning_plan = (
            relearning.create_relearning_plan(
                lesson,
                retest_test
            )
        )

        print()
        print(
            "Relearning Required: YES"
        )

        print(
            "Weak Areas:",
            relearning_plan["weak_areas"]
        )

        print(
            "Steps:",
            relearning_plan["steps"]
        )

        print()
        print(
            "Relearning Flow Test: PASS"
        )

    else:

        print(
            "Relearning Flow Test: FAIL"
        )


if __name__ == "__main__":
    main()