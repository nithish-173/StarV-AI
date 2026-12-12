import sys
import json
from pathlib import Path


# ============================================================
# PROJECT ROOT / PYTHON PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# FILE PATHS
# ============================================================

TARGET_DATASET = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_targeted_v7_2_pairs.jsonl"
)

EXISTING_DATASETS = [
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_pairs.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "paraphrase_pairs.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_targeted_v3_pairs.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_hard_negative_v5_pairs.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_relations_v6.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_relation_representations_v6.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_positive_augmentation_v7_1.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "unseen_paraphrase_pairs.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl",
]


# ============================================================
# LOAD JSONL
# ============================================================

def load_jsonl(path):

    records = []

    with open(path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as error:

                raise ValueError(
                    f"Invalid JSON in {path.name} "
                    f"at line {line_number}: {error}"
                )

            records.append(record)

    return records


# ============================================================
# BASIC VALIDATION
# ============================================================

print()
print("=" * 70)
print("V7.2 TARGETED DATASET VALIDATION")
print("=" * 70)

print()
print(f"Target dataset: {TARGET_DATASET}")


if not TARGET_DATASET.exists():

    print()
    print("ERROR: Target dataset does not exist.")
    print("=" * 70)
    sys.exit(1)


target_records = load_jsonl(TARGET_DATASET)


# ============================================================
# RECORD COUNT
# ============================================================

expected_count = 48
actual_count = len(target_records)

print()
print("-" * 70)
print("RECORD COUNT")
print("-" * 70)

print(f"Expected records : {expected_count}")
print(f"Actual records   : {actual_count}")


count_pass = actual_count == expected_count

print(
    "STATUS           : "
    + ("PASS" if count_pass else "FAIL")
)


# ============================================================
# REQUIRED FIELDS
# ============================================================

required_fields = {
    "id",
    "text_a",
    "text_b",
    "label",
}

missing_field_records = []

for index, record in enumerate(target_records, start=1):

    missing = required_fields - set(record.keys())

    if missing:

        missing_field_records.append(
            (
                index,
                sorted(missing),
            )
        )


print()
print("-" * 70)
print("REQUIRED FIELDS")
print("-" * 70)

if not missing_field_records:

    print("All records contain required fields.")
    fields_pass = True

else:

    fields_pass = False

    for index, missing in missing_field_records:

        print(
            f"Record {index}: missing {missing}"
        )

print(
    "STATUS: "
    + ("PASS" if fields_pass else "FAIL")
)


# ============================================================
# LABEL VALIDATION
# ============================================================

label_counts = {
    "SAME": 0,
    "DIFFERENT": 0,
}

invalid_labels = []

for index, record in enumerate(target_records, start=1):

    label = record.get("label")

    if isinstance(label, str):

        label = label.upper()

    if label not in label_counts:

        invalid_labels.append(
            (
                index,
                record.get("label"),
            )
        )

    else:

        label_counts[label] += 1


print()
print("-" * 70)
print("LABEL VALIDATION")
print("-" * 70)

print(f"SAME       : {label_counts['SAME']}")
print(f"DIFFERENT  : {label_counts['DIFFERENT']}")


labels_pass = (
    not invalid_labels
    and label_counts["SAME"] == 48
    and label_counts["DIFFERENT"] == 0
)

print(
    "STATUS     : "
    + ("PASS" if labels_pass else "FAIL")
)


if invalid_labels:

    print()
    print("Invalid labels:")

    for index, label in invalid_labels:

        print(
            f"Record {index}: {label}"
        )


# ============================================================
# DUPLICATE ID VALIDATION
# ============================================================

ids = [
    record.get("id")
    for record in target_records
]

duplicate_ids = sorted(
    {
        item
        for item in ids
        if ids.count(item) > 1
    }
)


print()
print("-" * 70)
print("DUPLICATE ID VALIDATION")
print("-" * 70)

print(
    f"Unique IDs : {len(set(ids))}"
)

print(
    f"Duplicate IDs: {len(duplicate_ids)}"
)


ids_pass = len(duplicate_ids) == 0

print(
    "STATUS     : "
    + ("PASS" if ids_pass else "FAIL")
)


if duplicate_ids:

    for duplicate_id in duplicate_ids:

        print(
            f"Duplicate ID: {duplicate_id}"
        )


# ============================================================
# DUPLICATE PAIR VALIDATION
# ============================================================

pairs = []

for record in target_records:

    text_a = str(
        record.get("text_a", "")
    ).strip().lower()

    text_b = str(
        record.get("text_b", "")
    ).strip().lower()

    pairs.append(
        (
            text_a,
            text_b,
        )
    )


duplicate_pairs = sorted(
    {
        pair
        for pair in pairs
        if pairs.count(pair) > 1
    }
)


print()
print("-" * 70)
print("DUPLICATE PAIR VALIDATION")
print("-" * 70)

print(
    f"Unique pairs   : {len(set(pairs))}"
)

print(
    f"Duplicate pairs: {len(duplicate_pairs)}"
)


pairs_pass = len(duplicate_pairs) == 0

print(
    "STATUS         : "
    + ("PASS" if pairs_pass else "FAIL")
)


# ============================================================
# OVERLAP WITH EXISTING DATASETS
# ============================================================

target_ids = {
    record.get("id")
    for record in target_records
}

target_pairs = set(pairs)

overlap_ids = set()
overlap_pairs = set()

dataset_results = []


for dataset_path in EXISTING_DATASETS:

    if not dataset_path.exists():

        dataset_results.append(
            (
                dataset_path.name,
                "NOT FOUND",
                0,
                0,
            )
        )

        continue


    records = load_jsonl(dataset_path)

    existing_ids = {
        record.get("id")
        for record in records
    }

    existing_pairs = set()

    for record in records:

        text_a = str(
            record.get(
                "text_a",
                record.get(
                    "sentence_a",
                    "",
                ),
            )
        ).strip().lower()

        text_b = str(
            record.get(
                "text_b",
                record.get(
                    "sentence_b",
                    "",
                ),
            )
        ).strip().lower()

        existing_pairs.add(
            (
                text_a,
                text_b,
            )
        )


    current_id_overlap = (
        target_ids & existing_ids
    )

    current_pair_overlap = (
        target_pairs & existing_pairs
    )

    overlap_ids.update(
        current_id_overlap
    )

    overlap_pairs.update(
        current_pair_overlap
    )

    dataset_results.append(
        (
            dataset_path.name,
            "FOUND",
            len(current_id_overlap),
            len(current_pair_overlap),
        )
    )


print()
print("-" * 70)
print("OVERLAP WITH EXISTING DATASETS")
print("-" * 70)

for (
    dataset_name,
    status,
    id_count,
    pair_count,
) in dataset_results:

    print(
        f"{dataset_name:<45} "
        f"ID overlap: {id_count:<3} "
        f"Pair overlap: {pair_count:<3}"
    )


overlap_pass = (
    len(overlap_ids) == 0
    and len(overlap_pairs) == 0
)

print()
print(
    f"Total overlapping IDs   : {len(overlap_ids)}"
)

print(
    f"Total overlapping pairs : {len(overlap_pairs)}"
)

print(
    "STATUS                   : "
    + ("PASS" if overlap_pass else "FAIL")
)


# ============================================================
# EMPTY TEXT VALIDATION
# ============================================================

empty_records = []

for index, record in enumerate(
    target_records,
    start=1,
):

    text_a = str(
        record.get("text_a", "")
    ).strip()

    text_b = str(
        record.get("text_b", "")
    ).strip()

    if not text_a or not text_b:

        empty_records.append(index)


print()
print("-" * 70)
print("EMPTY TEXT VALIDATION")
print("-" * 70)

print(
    f"Empty/invalid records: "
    f"{len(empty_records)}"
)


empty_pass = len(empty_records) == 0

print(
    "STATUS                : "
    + ("PASS" if empty_pass else "FAIL")
)


# ============================================================
# FINAL STATUS
# ============================================================

all_passed = (
    count_pass
    and fields_pass
    and labels_pass
    and ids_pass
    and pairs_pass
    and overlap_pass
    and empty_pass
)


print()
print("=" * 70)

if all_passed:

    print("V7.2 DATASET VALIDATION: PASSED")
    print()
    print("48/48 records are valid.")
    print("48/48 are SAME.")
    print("0 DIFFERENT records.")
    print("0 duplicate IDs.")
    print("0 duplicate pairs.")
    print("0 overlaps with existing datasets.")
    print()
    print("Dataset is ready for V7.2 training.")

else:

    print("V7.2 DATASET VALIDATION: FAILED")
    print()
    print("Dataset must NOT be used for training yet.")

print("=" * 70)