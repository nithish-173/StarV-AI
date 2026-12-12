import json
from collections import Counter
from pathlib import Path


class DatasetBuilderV2:

    def __init__(self):
        self.project_root = Path(__file__).resolve().parents[2]

        self.lessons_path = (
            self.project_root
            / "learning"
            / "dataset"
            / "lessons"
        )

        self.output_path = (
            self.project_root
            / "learning"
            / "dataset"
            / "training_data_candidate_v2.jsonl"
        )

    @staticmethod
    def require_text(value, field, lesson_id):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{lesson_id}: Invalid or missing '{field}'"
            )
        return value.strip()

    def build(self):

        if self.output_path.exists():
            raise FileExistsError(
                f"Candidate already exists. Preserving it:\n"
                f"{self.output_path}"
            )

        lesson_files = sorted(self.lessons_path.glob("*.json"))

        if not lesson_files:
            raise FileNotFoundError(
                f"No lesson files found: {self.lessons_path}"
            )

        records = []

        for lesson_file in lesson_files:

            print(f"Processing: {lesson_file.name}")

            with open(lesson_file, "r", encoding="utf-8") as file:
                data = json.load(file)

            if not isinstance(data, dict) or not isinstance(
                data.get("lesson"), dict
            ):
                raise ValueError(
                    f"Invalid lesson structure: {lesson_file.name}"
                )

            lesson = data["lesson"]

            lesson_id = self.require_text(
                lesson.get("id"), "id", lesson_file.name
            )
            subject = self.require_text(
                lesson.get("subject"), "subject", lesson_id
            )
            title = self.require_text(
                lesson.get("title"), "title", lesson_id
            )

            # Lesson record
            lesson_lines = [
                f"Subject: {subject}",
                f"Title: {title}",
            ]

            objectives = lesson.get("learning_objectives")

            if objectives is not None:
                if not isinstance(objectives, list):
                    raise ValueError(
                        f"{lesson_id}: learning_objectives must be a list"
                    )
                if not all(
                    isinstance(item, str) and item.strip()
                    for item in objectives
                ):
                    raise ValueError(
                        f"{lesson_id}: Invalid learning objective"
                    )
                if objectives:
                    lesson_lines.append(
                        "Objectives: " + " ".join(objectives)
                    )

            metadata = {
                key: lesson[key]
                for key in ("track", "level", "difficulty")
                if key in lesson
            }

            lesson_record = {
                "type": "lesson",
                "lesson_id": lesson_id,
                "text": "\n".join(lesson_lines),
            }

            if metadata:
                lesson_record["metadata"] = metadata

            records.append(lesson_record)

            # Concept records
            concepts = lesson.get("concepts", [])

            if not isinstance(concepts, list):
                raise ValueError(
                    f"{lesson_id}: concepts must be a list"
                )

            for concept in concepts:
                if not isinstance(concept, dict):
                    raise ValueError(
                        f"{lesson_id}: Invalid concept record"
                    )

                name = self.require_text(
                    concept.get("name"), "concept.name", lesson_id
                )
                description = self.require_text(
                    concept.get("description"),
                    "concept.description",
                    lesson_id,
                )

                records.append({
                    "type": "concept",
                    "lesson_id": lesson_id,
                    "text": (
                        f"Concept: {name}\n"
                        f"Description: {description}"
                    ),
                })

            # Example records: support strings and dictionaries
            examples = lesson.get("examples", [])

            if not isinstance(examples, list):
                raise ValueError(
                    f"{lesson_id}: examples must be a list"
                )

            for example in examples:

                if isinstance(example, str):
                    component = "Example"
                    example_values = [example]

                elif isinstance(example, dict):
                    component = (
                        example.get("component")
                        or example.get("concept")
                        or "Example"
                    )
                    example_values = example.get("examples", [])

                    if isinstance(example_values, str):
                        example_values = [example_values]

                    if not isinstance(example_values, list):
                        raise ValueError(
                            f"{lesson_id}: Invalid example values"
                        )

                else:
                    raise ValueError(
                        f"{lesson_id}: Unsupported example format"
                    )

                if not isinstance(component, str) or not component.strip():
                    raise ValueError(
                        f"{lesson_id}: Invalid example component"
                    )

                if not all(
                    isinstance(item, str) and item.strip()
                    for item in example_values
                ):
                    raise ValueError(
                        f"{lesson_id}: Invalid example entry"
                    )

                if example_values:
                    records.append({
                        "type": "example",
                        "lesson_id": lesson_id,
                        "text": (
                            f"Concept: {component.strip()}\n"
                            f"Examples: {', '.join(example_values)}"
                        ),
                    })

            # Practice records
            practice_questions = lesson.get(
                "practice_questions", []
            )

            if not isinstance(practice_questions, list):
                raise ValueError(
                    f"{lesson_id}: practice_questions must be a list"
                )

            for question in practice_questions:
                if not isinstance(question, dict):
                    raise ValueError(
                        f"{lesson_id}: Invalid practice question"
                    )

                question_text = self.require_text(
                    question.get("question"),
                    "practice.question",
                    lesson_id,
                )
                answer = self.require_text(
                    question.get("answer"),
                    "practice.answer",
                    lesson_id,
                )

                records.append({
                    "type": "practice",
                    "lesson_id": lesson_id,
                    "text": (
                        f"Question: {question_text}\n"
                        f"Answer: {answer}"
                    ),
                })

            # Assessment records - kept separate from practice
            test = lesson.get("test")

            if test is not None:
                if not isinstance(test, dict):
                    raise ValueError(
                        f"{lesson_id}: test must be an object"
                    )

                questions = test.get("questions", [])

                if not isinstance(questions, list):
                    raise ValueError(
                        f"{lesson_id}: test.questions must be a list"
                    )

                passing_score = test.get("passing_score")

                if passing_score is not None:
                    if (
                        not isinstance(passing_score, (int, float))
                        or isinstance(passing_score, bool)
                        or not 0 <= passing_score <= 100
                    ):
                        raise ValueError(
                            f"{lesson_id}: Invalid passing_score"
                        )

                for question in questions:
                    if not isinstance(question, dict):
                        raise ValueError(
                            f"{lesson_id}: Invalid assessment question"
                        )

                    question_text = self.require_text(
                        question.get("question"),
                        "test.question",
                        lesson_id,
                    )
                    answer = self.require_text(
                        question.get("answer"),
                        "test.answer",
                        lesson_id,
                    )

                    assessment_record = {
                        "type": "assessment",
                        "lesson_id": lesson_id,
                        "text": (
                            f"Question: {question_text}\n"
                            f"Answer: {answer}"
                        ),
                    }

                    if passing_score is not None:
                        assessment_record["passing_score"] = (
                            passing_score
                        )

                    records.append(assessment_record)

        # Validate all records before writing
        allowed_types = {
            "lesson",
            "concept",
            "example",
            "practice",
            "assessment",
        }

        for index, record in enumerate(records):
            if record.get("type") not in allowed_types:
                raise ValueError(
                    f"Invalid record type at index {index}"
                )

            if not record.get("lesson_id"):
                raise ValueError(
                    f"Missing lesson_id at index {index}"
                )

            if not isinstance(record.get("text"), str) or not (
                record["text"].strip()
            ):
                raise ValueError(
                    f"Empty record text at index {index}"
                )

        # Write temporary file first, then publish candidate
        temp_path = self.output_path.with_suffix(".tmp")

        try:
            with open(temp_path, "x", encoding="utf-8") as file:
                for record in records:
                    file.write(
                        json.dumps(
                            record,
                            ensure_ascii=False
                        ) + "\n"
                    )

            # Verify the generated JSONL
            with open(temp_path, "r", encoding="utf-8") as file:
                verified_records = [
                    json.loads(line)
                    for line in file
                    if line.strip()
                ]

            if len(verified_records) != len(records):
                raise ValueError("Generated record count mismatch")

            if self.output_path.exists():
                raise FileExistsError(
                    "Candidate appeared during build; preserving it."
                )

            temp_path.rename(self.output_path)

        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise

        counts = Counter(record["type"] for record in records)

        print("\n========== BUILD SUMMARY ==========")
        print(f"Lessons processed: {len(lesson_files)}")
        print(f"Total records: {len(records)}")

        for record_type in sorted(allowed_types):
            print(
                f"{record_type}: {counts.get(record_type, 0)}"
            )

        print(f"\nCandidate saved to:\n{self.output_path}")

        return len(records)


if __name__ == "__main__":
    print("=== PERSONAL AI DATASET BUILDER V2 ===")

    builder = DatasetBuilderV2()
    count = builder.build()

    print(f"\nCandidate records created: {count}")
    print("DATASET BUILDER V2: SUCCESS")
