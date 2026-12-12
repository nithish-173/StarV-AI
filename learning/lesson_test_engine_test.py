from learning.dataset.dataset_loader import DatasetLoader
from learning.lesson_test_engine import LessonTestEngine


def main():
    dataset = DatasetLoader()
    test_engine = LessonTestEngine()

    lesson_names = dataset.list_lessons()

    if not lesson_names:
        print("Lesson Test Engine Test: FAIL")
        return

    lesson = dataset.load_lesson(lesson_names[0])

    if lesson is None:
        print("Lesson Test Engine Test: FAIL")
        return

    questions = test_engine.get_questions(lesson)

    if not questions:
        print("Lesson Test Engine Test: FAIL")
        return

    # Use the answers stored in the lesson itself
    # only to verify that the evaluation mechanism works.
    answers = [
        question.get("answer", "")
        for question in questions
    ]

    result = test_engine.evaluate_answers(
        lesson,
        answers
    )

    expected_total = len(questions)

    if result["total_questions"] != expected_total:
        print("Lesson Test Engine Test: FAIL")
        return

    if result["score"] != expected_total:
        print("Lesson Test Engine Test: FAIL")
        return

    if result["percentage"] != 100:
        print("Lesson Test Engine Test: FAIL")
        return

    if not result["passed"]:
        print("Lesson Test Engine Test: FAIL")
        return

    print("Lesson:", lesson.get("lesson", {}).get("title"))
    print("Questions:", result["total_questions"])
    print("Score:", result["score"])
    print("Percentage:", result["percentage"])
    print("Passed:", result["passed"])
    print("Lesson Test Engine Test: PASS")


if __name__ == "__main__":
    main()