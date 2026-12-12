from learning.dataset.dataset_loader import DatasetLoader
from learning.relearning_engine import RelearningEngine
from learning.relearning_executor import RelearningExecutor


def main():

    dataset = DatasetLoader()

    lesson_name = dataset.list_lessons()[0]

    lesson = dataset.load_lesson(
        lesson_name
    )

    # Simulated relearning plan
    relearning_engine = RelearningEngine()

    failed_test = {
        "details": [
            {
                "question": "Which component processes instructions?",
                "correct": False
            }
        ]
    }

    relearning_plan = (
        relearning_engine.create_relearning_plan(
            lesson,
            failed_test
        )
    )

    executor = RelearningExecutor()

    result = executor.execute(
        lesson,
        relearning_plan
    )

    print(
        "Lesson:",
        result["lesson"]
    )

    print(
        "Weak Areas:",
        result["weak_areas"]
    )

    print(
        "Executed Steps:"
    )

    for step in result["executed_steps"]:
        print(
            step["stage"],
            "->",
            step["status"]
        )

    print()

    if result["status"] == "RELEARNING_COMPLETED":
        print(
            "Relearning Executor Test: PASS"
        )
    else:
        print(
            "Relearning Executor Test: FAIL"
        )


if __name__ == "__main__":
    main()