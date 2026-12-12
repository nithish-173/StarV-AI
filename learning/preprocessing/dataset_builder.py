import json
from pathlib import Path


class DatasetBuilder:

    def __init__(self):

        project_root = Path(__file__).resolve().parents[2]

        self.lessons_path = (
            project_root
            / "learning"
            / "dataset"
            / "lessons"
        )

        self.output_path = (
            project_root
            / "learning"
            / "dataset"
            / "training_data.jsonl"
        )


    def build(self):

        lessons = sorted(
            self.lessons_path.glob("*.json")
        )

        if not lessons:

            raise FileNotFoundError(
                f"No lesson files found in:\n"
                f"{self.lessons_path}"
            )

        records = []

        for lesson_file in lessons:

            print(
                f"Processing: {lesson_file.name}"
            )

            with open(
                lesson_file,
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

            if "lesson" not in data:

                raise ValueError(
                    f"Invalid lesson format: "
                    f"{lesson_file.name}"
                )

            lesson = data["lesson"]

            lesson_id = lesson["id"]


            # --------------------------------------------------
            # Lesson
            # --------------------------------------------------

            records.append({
                "type": "lesson",
                "lesson_id": lesson_id,
                "text": (
                    f"Subject: {lesson['subject']}\n"
                    f"Title: {lesson['title']}\n"
                    f"Objectives: "
                    f"{' '.join(lesson['learning_objectives'])}"
                )
            })


            # --------------------------------------------------
            # Concepts
            # --------------------------------------------------

            for concept in lesson.get(
                "concepts",
                []
            ):

                records.append({
                    "type": "concept",
                    "lesson_id": lesson_id,
                    "text": (
                        f"Concept: {concept['name']}\n"
                        f"Description: "
                        f"{concept['description']}"
                    )
                })


            # --------------------------------------------------
            # Examples
            # --------------------------------------------------

            for example in lesson.get(
                "examples",
                []
            ):

                component = example.get(
                    "component",
                    example.get(
                        "concept",
                        "Example"
                    )
                )

                examples = example.get(
                    "examples",
                    []
                )

                records.append({
                    "type": "example",
                    "lesson_id": lesson_id,
                    "text": (
                        f"Concept: {component}\n"
                        f"Examples: "
                        f"{', '.join(examples)}"
                    )
                })


            # --------------------------------------------------
            # Practice questions
            # --------------------------------------------------

            for question in lesson.get(
                "practice_questions",
                []
            ):

                records.append({
                    "type": "practice",
                    "lesson_id": lesson_id,
                    "text": (
                        f"Question: "
                        f"{question['question']}\n"
                        f"Answer: "
                        f"{question['answer']}"
                    )
                })


        # --------------------------------------------------
        # Save training dataset
        # --------------------------------------------------

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            self.output_path,
            "w",
            encoding="utf-8"
        ) as file:

            for record in records:

                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )


        return len(records)


if __name__ == "__main__":

    builder = DatasetBuilder()

    print(
        "=== PERSONAL AI DATASET BUILDER ==="
    )

    record_count = builder.build()

    print(
        f"\nTraining records created: "
        f"{record_count}"
    )

    print(
        f"Dataset saved to:\n"
        f"{builder.output_path}"
    )

    print(
        "\nDATASET BUILDER: WORKING"
    )