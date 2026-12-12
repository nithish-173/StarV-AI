from learning.dataset.dataset_loader import DatasetLoader
from learning.evaluation.evaluation_benchmark import EvaluationBenchmark
from learning.retest_engine import RetestEngine
from learning.lesson_test_engine import LessonTestEngine


def main():

    dataset = DatasetLoader()
    evaluation = EvaluationBenchmark()
    retest = RetestEngine()
    test_engine = LessonTestEngine()

    lessons = dataset.list_lessons()

    if not lessons:
        print("No lessons found.")
        return

    lesson = dataset.load_lesson(
        lessons[0]
    )

    questions = test_engine.get_questions(
        lesson
    )

    # --------------------------------------------------
    # FIRST TEST
    # Intentionally give wrong answers
    # --------------------------------------------------

    wrong_answers = [
        "WRONG_ANSWER"
        for _ in questions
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

    # --------------------------------------------------
    # FIRST EVALUATION
    # --------------------------------------------------

    first_evaluation = evaluation.evaluate(
        subject=lesson["lesson"].get(
            "subject",
            ""
        ),
        level=lesson["lesson"].get(
            "level",
            ""
        ),
        score=first_test["score"],
        total_questions=first_test[
            "total_questions"
        ]
    )

    print(
        "First Evaluation:",
        first_evaluation["evaluation"]
    )

    # --------------------------------------------------
    # RETEST DECISION
    # --------------------------------------------------

    should_retest = retest.should_retest(
        first_evaluation
    )

    print(
        "Should Retest:",
        should_retest
    )

    if not should_retest:

        print(
            "Retest Flow Test: FAIL"
        )

        return

    # --------------------------------------------------
    # CREATE RETEST PLAN
    # --------------------------------------------------

    retest_plan = retest.create_retest_plan(
        lesson,
        first_evaluation
    )

    print(
        "Retest Plan:",
        retest_plan
    )

    # --------------------------------------------------
    # RETEST
    # Give correct answers this time
    # --------------------------------------------------

    correct_answers = [
        question.get(
            "answer",
            ""
        )
        for question in questions
    ]

    retest_result = retest.execute_retest(
        lesson,
        test_engine,
        correct_answers
    )

    print(
        "Retest Result:",
        retest_result["result"]["score"],
        "/",
        retest_result["result"][
            "total_questions"
        ],
        "|",
        retest_result["result"][
            "percentage"
        ],
        "%"
    )

    # --------------------------------------------------
    # RE-EVALUATE
    # --------------------------------------------------

    retest_test = retest_result["result"]

    final_evaluation = evaluation.evaluate(
        subject=lesson["lesson"].get(
            "subject",
            ""
        ),
        level=lesson["lesson"].get(
            "level",
            ""
        ),
        score=retest_test["score"],
        total_questions=retest_test[
            "total_questions"
        ]
    )

    print(
        "Final Evaluation:",
        final_evaluation["evaluation"]
    )

    # --------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------

    if (
        not first_evaluation["evaluation"]["passed"]
        and should_retest
        and final_evaluation["evaluation"]["passed"]
    ):

        print()
        print(
            "FAIL → RETEST → PASS"
        )
        print(
            "Retest Flow Test: PASS"
        )

    else:

        print(
            "Retest Flow Test: FAIL"
        )


if __name__ == "__main__":
    main()