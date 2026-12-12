
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "learning" / "dataset"

FILES = [
    "semantic_pairs.jsonl",
    "paraphrase_pairs.jsonl",
    "semantic_targeted_v3_pairs.jsonl",
    "semantic_positive_augmentation_v7_1.jsonl",
    "semantic_targeted_v7_2_pairs.jsonl",
    "semantic_entity_generalization_v7_4.jsonl",
    "semantic_relation_equivalence_v7_5.jsonl",
    "semantic_expansion_v1_approved.jsonl",
]


def normalize(text):
    return " ".join(str(text).casefold().split())


def get_text(row, candidates):
    for key in candidates:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def get_label(row):
    for key in (
        "label",
        "same",
        "is_same",
        "is_equivalent",
        "target_label",
        "similar",
    ):
        if key not in row:
            continue

        value = row[key]

        if isinstance(value, bool):
            return int(value)

        if isinstance(value, (int, float)) and value in (0, 1):
            return int(value)

        if isinstance(value, str):
            value = value.strip().casefold()

            if value in (
                "1", "true", "same", "similar", "equivalent"
            ):
                return 1

            if value in (
                "0", "false", "different",
                "dissimilar", "not equivalent"
            ):
                return 0

    return None


groups = defaultdict(list)
skipped_missing_text = 0
skipped_missing_label = 0
total_valid_records = 0

for filename in FILES:
    path = DATA / filename

    if not path.exists():
        print(f"ERROR: Missing file: {path}")
        raise SystemExit(1)

    print(f"Reading: {filename}")

    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                print(
                    f"ERROR: Invalid JSON: "
                    f"{filename}:{line_no}: {exc}"
                )
                raise SystemExit(1)

            if not isinstance(row, dict):
                print(
                    f"WARNING: Non-object JSON row: "
                    f"{filename}:{line_no}"
                )
                continue

            # Support both formats used by the datasets.
            a = get_text(
                row,
                (
                    "text_a",
                    "sentence_a",
                    "sentence1",
                    "text_1",
                    "text1",
                ),
            )
            b = get_text(
                row,
                (
                    "text_b",
                    "sentence_b",
                    "sentence2",
                    "text_2",
                    "text2",
                ),
            )
            label = get_label(row)

            if not a or not b:
                skipped_missing_text += 1
                continue

            if label is None:
                skipped_missing_label += 1
                continue

            total_valid_records += 1

            # Unordered comparison: A-B equals B-A.
            pair = tuple(sorted((normalize(a), normalize(b))))

            groups[pair].append(
                {
                    "file": filename,
                    "line": line_no,
                    "text_a": a,
                    "text_b": b,
                    "label": label,
                }
            )


duplicates = {
    pair: rows
    for pair, rows in groups.items()
    if len(rows) > 1
}

conflicts = {
    pair: rows
    for pair, rows in duplicates.items()
    if len({row["label"] for row in rows}) > 1
}

print("\n" + "=" * 68)
print("PERSONAL-AI — READ-ONLY DUPLICATE INSPECTION")
print("=" * 68)
print(f"Files inspected: {len(FILES)}")
print(f"Valid records inspected: {total_valid_records}")
print(f"Unique valid unordered pairs: {len(groups)}")
print(f"Duplicate groups: {len(duplicates)}")
print(
    "Extra duplicate rows: "
    f"{sum(len(rows) - 1 for rows in duplicates.values())}"
)
print(f"Conflicting-label duplicate groups: {len(conflicts)}")
print(f"Skipped rows with missing text: {skipped_missing_text}")
print(f"Skipped rows with missing/unrecognized label: {skipped_missing_label}")

for number, (pair, rows) in enumerate(duplicates.items(), 1):
    print(f"\nDUPLICATE GROUP {number}")
    print(f"Text A: {rows[0]['text_a']}")
    print(f"Text B: {rows[0]['text_b']}")

    for row in rows:
        label_name = (
            "SAME" if row["label"] == 1 else "DIFFERENT"
        )
        print(
            f"  {row['file']}:{row['line']} "
            f"| label={label_name}"
        )

    labels = {row["label"] for row in rows}

    if len(labels) > 1:
        status = "CONFLICTING LABELS — INVESTIGATE"
    else:
        status = "SAME LABEL — REVIEW WHETHER DUPLICATION IS INTENTIONAL"

    print(f"  STATUS: {status}")

print("\nNo dataset files or model checkpoints were modified.")
print("=" * 68)
