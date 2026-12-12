import json
import os
import sys
from collections import Counter


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


DATASET_PATH = os.path.join(
    PROJECT_ROOT,
    "learning",
    "dataset",
    "semantic_relations_v6.jsonl",
)


REQUIRED_FIELDS = [
    "subject",
    "relation",
    "object",
    "text",
    "concept",
]


def validate_dataset():
    print("==========================================")
    print("V6 SEMANTIC RELATION DATASET VALIDATION")
    print("==========================================")
    print()

    records = []
    errors = []

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            # Ignore blank lines
            if not line:
                continue

            try:
                item = json.loads(line)

            except json.JSONDecodeError as exc:
                errors.append(
                    f"Line {line_number}: "
                    f"invalid JSON - {exc}"
                )
                continue

            if not isinstance(item, dict):
                errors.append(
                    f"Line {line_number}: "
                    "record is not an object"
                )
                continue

            missing_fields = [
                field
                for field in REQUIRED_FIELDS
                if field not in item
            ]

            if missing_fields:
                errors.append(
                    f"Line {line_number}: "
                    f"missing fields: {missing_fields}"
                )
                continue

            empty_fields = [
                field
                for field in REQUIRED_FIELDS
                if not isinstance(item[field], str)
                or not item[field].strip()
            ]

            if empty_fields:
                errors.append(
                    f"Line {line_number}: "
                    f"empty fields: {empty_fields}"
                )
                continue

            records.append(item)

    print(f"Records loaded : {len(records)}")
    print()

    # --------------------------------------------------------
    # Concept statistics
    # --------------------------------------------------------

    concept_counts = Counter(
        item["concept"]
        for item in records
    )

    relation_counts = Counter(
        item["relation"]
        for item in records
    )

    print("Concept distribution")
    print("--------------------")

    for concept, count in sorted(
        concept_counts.items()
    ):
        print(
            f"{concept:12s}: {count}"
        )

    print()

    # --------------------------------------------------------
    # Relation statistics
    # --------------------------------------------------------

    print("Relation distribution")
    print("---------------------")

    for relation, count in sorted(
        relation_counts.items()
    ):
        print(
            f"{relation:20s}: {count}"
        )

    print()

    # --------------------------------------------------------
    # Duplicate detection
    # --------------------------------------------------------

    seen = set()
    duplicates = []

    for index, item in enumerate(
        records,
        start=1,
    ):

        key = (
            item["subject"].strip().lower(),
            item["relation"].strip().lower(),
            item["object"].strip().lower(),
            item["text"].strip().lower(),
            item["concept"].strip().lower(),
        )

        if key in seen:
            duplicates.append(index)
        else:
            seen.add(key)

    if duplicates:
        errors.append(
            "Duplicate records found at "
            f"record numbers: {duplicates}"
        )

    # --------------------------------------------------------
    # Basic semantic consistency
    # --------------------------------------------------------

    invalid_relationships = []

    for index, item in enumerate(
        records,
        start=1,
    ):

        subject = item["subject"].strip()
        relation = item["relation"].strip()
        object_value = item["object"].strip()

        if (
            subject.lower()
            == object_value.lower()
        ):
            invalid_relationships.append(index)

        if not relation:
            invalid_relationships.append(index)

    if invalid_relationships:
        errors.append(
            "Invalid relationship records: "
            f"{invalid_relationships}"
        )

    # --------------------------------------------------------
    # Final validation result
    # --------------------------------------------------------

    print("Validation")
    print("----------")

    if errors:

        print("Validation: FAIL")
        print()

        for error in errors:
            print(f"- {error}")

        return False

    print("Validation: PASS")
    print()

    print(
        "All records contain the required fields."
    )

    print(
        "No duplicate records were found."
    )

    print(
        "All subject -> relation -> object "
        "relationships are structurally valid."
    )

    return True


if __name__ == "__main__":
    validate_dataset()