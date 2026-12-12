import json
from pathlib import Path


class DatasetValidator:
    def __init__(self):
        self.dataset_file = (
            Path(__file__).parent.parent
            / "dataset"
            / "training_data.jsonl"
        )

    def validate(self):
        if not self.dataset_file.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.dataset_file}"
            )

        total_records = 0
        invalid_records = 0

        with open(
            self.dataset_file,
            "r",
            encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(file, start=1):
                line = line.strip()

                if not line:
                    continue

                try:
                    record = json.loads(line)

                    if "type" not in record:
                        invalid_records += 1
                        continue

                    if "lesson_id" not in record:
                        invalid_records += 1
                        continue

                    if "text" not in record:
                        invalid_records += 1
                        continue

                    if not isinstance(record["text"], str):
                        invalid_records += 1
                        continue

                    if not record["text"].strip():
                        invalid_records += 1
                        continue

                    total_records += 1

                except json.JSONDecodeError:
                    invalid_records += 1

        return {
            "total_records": total_records,
            "invalid_records": invalid_records,
            "valid": invalid_records == 0
        }


if __name__ == "__main__":
    validator = DatasetValidator()

    print("=== PERSONAL AI DATASET VALIDATOR ===")

    result = validator.validate()

    print(f"\nTotal records: {result['total_records']}")
    print(f"Invalid records: {result['invalid_records']}")
    print(f"Dataset valid: {result['valid']}")

    if result["valid"]:
        print("\nDATASET VALIDATION: PASSED")
    else:
        print("\nDATASET VALIDATION: FAILED")