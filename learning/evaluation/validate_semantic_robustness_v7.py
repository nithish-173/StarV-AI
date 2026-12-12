import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    BASE_DIR
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)


def main():

    records = []

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            record = json.loads(line)

            required_fields = {
                "text_a",
                "text_b",
                "label",
            }

            if not required_fields.issubset(
                record.keys()
            ):
                raise ValueError(
                    f"Missing field at line "
                    f"{line_number}"
                )

            if record["label"] not in (0, 1):
                raise ValueError(
                    f"Invalid label at line "
                    f"{line_number}"
                )

            if not record["text_a"].strip():
                raise ValueError(
                    f"Empty text_a at line "
                    f"{line_number}"
                )

            if not record["text_b"].strip():
                raise ValueError(
                    f"Empty text_b at line "
                    f"{line_number}"
                )

            records.append(record)

    same_count = sum(
        record["label"] == 1
        for record in records
    )

    different_count = sum(
        record["label"] == 0
        for record in records
    )

    print("=" * 50)
    print("V7 ROBUSTNESS DATASET VALIDATION")
    print("=" * 50)

    print(
        "Total records:",
        len(records)
    )

    print(
        "SAME:",
        same_count
    )

    print(
        "DIFFERENT:",
        different_count
    )

    print()

    if len(records) != 40:
        raise ValueError(
            "Expected exactly 40 records."
        )

    if same_count != 24:
        raise ValueError(
            "Expected 24 SAME records."
        )

    if different_count != 16:
        raise ValueError(
            "Expected 16 DIFFERENT records."
        )

    print("Validation: PASS")


if __name__ == "__main__":
    main()