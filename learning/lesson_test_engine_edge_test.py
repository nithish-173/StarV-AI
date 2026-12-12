from learning.dataset.dataset_loader import DatasetLoader
from learning.lesson_test_engine import LessonTestEngine


def main():
    dataset = DatasetLoader()
    test_engine = LessonTestEngine()

    lesson_names = dataset.list_lessons()

    if not lesson_names:
        print("Lesson Test Engine Edge Test: FAIL")
        return

    lesson = dataset.load_lesson(lesson_names[0])

    if lesson is None:
        print("Lesson Test Engine Edge Test: FAIL")
        return

    questions = test_engine.get_questions(lesson)

    if len(questions) != 5:
        print("Lesson Test Engine Edge Test: FAIL")
        return

    # Test 1: 5/5 → 100% → PASS
    all_correct = [
        question.get("answer", "")
        for question in questions
    ]

    result_100 = test_engine.evaluate_answers(
        lesson,
        all_correct
    )

    if result_100["score"] != 5:
        print("100% score test: FAIL")
        return

    if result_100["percentage"] != 100:
        print("100% percentage test: FAIL")
        return

    if not result_100["passed"]:
        print("100% pass test: FAIL")
        return

    # Test 2: 4/5 → 80% → PASS
    four_correct = [
        questions[0].get("answer", ""),
        questions[1].get("answer", ""),
        questions[2].get("answer", ""),
        questions[3].get("answer", ""),
        "WRONG_ANSWER"
    ]

    result_80 = test_engine.evaluate_answers(
        lesson,
        four_correct
    )

    if result_80["score"] != 4:
        print("80% score test: FAIL")
        return

    if result_80["percentage"] != 80:
        print("80% percentage test: FAIL")
        return

    if not result_80["passed"]:
        print("80% pass test: FAIL")
        return

    # Test 3: 3/5 → 60% → FAIL
    three_correct = [
        questions[0].get("answer", ""),
        questions[1].get("answer", ""),
        questions[2].get("answer", ""),
        "WRONG_ANSWER",
        "WRONG_ANSWER"
    ]

    result_60 = test_engine.evaluate_answers(
        lesson,
        three_correct
    )

    if result_60["score"] != 3:
        print("60% score test: FAIL")
        return

    if result_60["percentage"] != 60:
        print("60% percentage test: FAIL")
        return

    if result_60["passed"]:
        print("60% fail test: FAIL")
        return

    print("5/5:", result_100["percentage"], "%", result_100["passed"])
    print("4/5:", result_80["percentage"], "%", result_80["passed"])
    print("3/5:", result_60["percentage"], "%", result_60["passed"])
    print("Lesson Test Engine Edge Test: PASS")


if __name__ == "__main__":
    main()