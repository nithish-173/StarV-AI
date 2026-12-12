import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "learning" / "dataset"

TARGET_FILE = DATASET_DIR / "semantic_positive_augmentation_v7_1.jsonl"

SOURCE_FILES = [
    DATASET_DIR / "paraphrase_pairs.jsonl",
    DATASET_DIR / "semantic_targeted_v3_pairs.jsonl",
    DATASET_DIR / "unseen_paraphrase_pairs.jsonl",
    DATASET_DIR / "semantic_robustness_v7.jsonl",
]


def normalize(text):
    return " ".join(text.lower().strip().split())


def pair_key(sentence_a, sentence_b):
    a = normalize(sentence_a)
    b = normalize(sentence_b)

    # A-B and B-A are treated as the same pair.
    return tuple(sorted((a, b)))


def load_jsonl(file_path):
    records = []

    if not file_path.exists():
        print(f"WARNING: File not found:")
        print(f"         {file_path}")
        return records

    with file_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                print(
                    f"WARNING: Invalid JSON "
                    f"{file_path.name}:{line_number}: {exc}"
                )
                continue

            records.append(record)

    return records


def main():

    print("=" * 60)
    print("V7.1 POSITIVE AUGMENTATION DATASET VALIDATION")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. Load target dataset
    # ---------------------------------------------------------

    target_records = load_jsonl(TARGET_FILE)

    print()
    print(f"Target records found : {len(target_records)}")

    if not target_records:
        print()
        print("VALIDATION FAILED")
        print("Target dataset is empty or missing.")
        return

    # ---------------------------------------------------------
    # 2. Basic record validation
    # ---------------------------------------------------------

    errors = []

    required_fields = {
        "id",
        "sentence_a",
        "sentence_b",
        "label",
    }

    ids = set()
    pair_keys = set()

    same_count = 0
    different_count = 0

    for index, record in enumerate(target_records, start=1):

        missing = required_fields - set(record.keys())

        if missing:
            errors.append(
                f"Record {index}: missing fields "
                f"{sorted(missing)}"
            )
            continue

        record_id = record["id"]

        if record_id in ids:
            errors.append(
                f"Record {index}: duplicate ID '{record_id}'"
            )

        ids.add(record_id)

        sentence_a = normalize(record["sentence_a"])
        sentence_b = normalize(record["sentence_b"])

        if not sentence_a:
            errors.append(
                f"Record {index}: sentence_a is empty"
            )

        if not sentence_b:
            errors.append(
                f"Record {index}: sentence_b is empty"
            )

        if sentence_a == sentence_b:
            errors.append(
                f"Record {index}: sentence_a and sentence_b "
                f"are identical"
            )

        if record["label"] == 1:
            same_count += 1

        elif record["label"] == 0:
            different_count += 1

        else:
            errors.append(
                f"Record {index}: invalid label "
                f"{record['label']}; expected 0 or 1"
            )

        key = pair_key(sentence_a, sentence_b)

        if key in pair_keys:
            errors.append(
                f"Record {index}: duplicate sentence pair"
            )

        pair_keys.add(key)

    # ---------------------------------------------------------
    # 3. Check expected V7.1 structure
    # ---------------------------------------------------------

    if len(target_records) != 48:
        errors.append(
            f"Expected 48 records, found {len(target_records)}"
        )

    if same_count != 48:
        errors.append(
            f"Expected 48 SAME records, found {same_count}"
        )

    if different_count != 0:
        errors.append(
            f"Expected 0 DIFFERENT records, "
            f"found {different_count}"
        )

    # ---------------------------------------------------------
    # 4. Load all protected/source datasets
    # ---------------------------------------------------------

    print()
    print("-" * 60)
    print("Checking existing datasets for overlap...")
    print("-" * 60)

    existing_pairs = set()

    for source_file in SOURCE_FILES:

        records = load_jsonl(source_file)

        print(
            f"{source_file.name:<45} "
            f"{len(records):>5} records"
        )

        for record in records:

            if (
                "sentence_a" not in record
                or "sentence_b" not in record
            ):
                continue

            key = pair_key(
                record["sentence_a"],
                record["sentence_b"]
            )

            existing_pairs.add(key)

    # ---------------------------------------------------------
    # 5. Compare V7.1 dataset against existing datasets
    # ---------------------------------------------------------

    overlap_pairs = []

    for record in target_records:

        key = pair_key(
            record["sentence_a"],
            record["sentence_b"]
        )

        if key in existing_pairs:
            overlap_pairs.append(record)

    if overlap_pairs:

        errors.append(
            f"Found {len(overlap_pairs)} overlapping "
            f"pairs in existing datasets."
        )

    # ---------------------------------------------------------
    # 6. Print summary
    # ---------------------------------------------------------

    print()
    print("=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    print(f"Target records       : {len(target_records)}")
    print(f"SAME records         : {same_count}")
    print(f"DIFFERENT records    : {different_count}")
    print(f"Unique IDs           : {len(ids)}")
    print(f"Unique pairs         : {len(pair_keys)}")
    print(f"Existing pairs found : {len(existing_pairs)}")
    print(f"Overlap count        : {len(overlap_pairs)}")

    print()

    # ---------------------------------------------------------
    # 7. Final result
    # ---------------------------------------------------------

    if errors:

        print("V7.1 DATASET VALIDATION: FAILED")
        print("-" * 60)

        for error in errors:
            print(f"ERROR: {error}")

        if overlap_pairs:

            print()
            print("Overlapping records:")
            print("-" * 60)

            for record in overlap_pairs:
                print(
                    f"{record['id']}: "
                    f"{record['sentence_a']} "
                    f"<-> "
                    f"{record['sentence_b']}"
                )

        print()
        print("Do NOT start training yet.")

    else:

        print("V7.1 DATASET VALIDATION: PASSED")
        print("-" * 60)
        print("48/48 records are valid.")
        print("48/48 are SAME.")
        print("0 DIFFERENT records.")
        print("0 duplicate IDs.")
        print("0 duplicate pairs.")
        print("0 overlaps with protected datasets.")
        print()
        print("Dataset is ready for V7.1 training.")


if __name__ == "__main__":
    main()