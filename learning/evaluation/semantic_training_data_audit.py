
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "learning" / "dataset"

# V7.5 training datasets only.
TRAINING_FILES = [
    "semantic_pairs.jsonl",
    "paraphrase_pairs.jsonl",
    "semantic_targeted_v3_pairs.jsonl",
    "semantic_positive_augmentation_v7_1.jsonl",
    "semantic_targeted_v7_2_pairs.jsonl",
    "semantic_entity_generalization_v7_4.jsonl",
    "semantic_relation_equivalence_v7_5.jsonl",
]

PAIR_KEYS = [
    ("text_a", "text_b"),
    ("sentence_a", "sentence_b"),
]

MAX_EXAMPLES_PER_SECTION = 30


def load_records():
    records = []

    for filename in TRAINING_FILES:
        path = DATASET_DIR / filename

        if not path.exists():
            raise FileNotFoundError(f"Missing training dataset: {path}")

        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                record = json.loads(line)

                pair = None
                for key_a, key_b in PAIR_KEYS:
                    if (
                        isinstance(record.get(key_a), str)
                        and isinstance(record.get(key_b), str)
                    ):
                        pair = (record[key_a], record[key_b])
                        break

                if pair is None:
                    continue

                label = normalize_label(record.get("label"))

                records.append({
                    "file": filename,
                    "line": line_number,
                    "a": pair[0],
                    "b": pair[1],
                    "label": label,
                    "id": record.get("id"),
                })

    return records


def normalize_label(value):
    if isinstance(value, str):
        value = value.strip().upper()
        if value in {"SAME", "DIFFERENT"}:
            return value

    if isinstance(value, (int, float)):
        if value == 1:
            return "SAME"
        if value == 0:
            return "DIFFERENT"

    return "INVALID_OR_MISSING"


def normalize_text(text):
    # Case and whitespace normalization only.
    # No synonym replacement or semantic rewriting.
    return " ".join(text.casefold().split())


def unordered_pair(a, b):
    left = normalize_text(a)
    right = normalize_text(b)
    return tuple(sorted((left, right)))


def show_record(record):
    print(
        f"  {record['file']}:{record['line']} "
        f"[{record['label']}]"
    )
    print(f"    A: {record['a']}")
    print(f"    B: {record['b']}")


def print_section(title, examples):
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)

    if not examples:
        print("No findings.")
        return

    for example in examples[:MAX_EXAMPLES_PER_SECTION]:
        # Each duplicate/conflict group contains multiple records.
        if isinstance(example, (list, tuple)):
            print(f"\nGroup contains {len(example)} record(s):")
            for record in example:
                show_record(record)
        else:
            show_record(example)

    if len(examples) > MAX_EXAMPLES_PER_SECTION:
        print(
            f"... {len(examples) - MAX_EXAMPLES_PER_SECTION} "
            "additional findings omitted."
        )


def main():
    print("=" * 76)
    print("PAIR-LEVEL TRAINING DATA DIAGNOSTIC — READ ONLY")
    print("=" * 76)
    print("Project:", ROOT)
    print("Datasets: V7.5 training sources only")
    print("Normalization: lowercase + whitespace")
    print("No training, checkpoint loading, or file modification.")
    print()

    records = load_records()
    label_counts = Counter(record["label"] for record in records)

    print("Pair records:", len(records))
    print("Label counts:", dict(label_counts))

    # 1. Exact same unordered pair appears multiple times.
    pair_groups = defaultdict(list)
    for record in records:
        pair_groups[unordered_pair(record["a"], record["b"])].append(record)

    duplicate_groups = [
        group for group in pair_groups.values()
        if len(group) > 1
    ]

    duplicate_extras = sum(len(group) - 1 for group in duplicate_groups)

    print("\nExact normalized unordered-pair groups:", len(pair_groups))
    print("Duplicate groups:", len(duplicate_groups))
    print("Extra repeated records:", duplicate_extras)

    duplicate_examples = sorted(
        duplicate_groups,
        key=lambda group: (-len(group), group[0]["file"], group[0]["line"]),
    )

    print_section("1. EXACT / REVERSED PAIR REPETITION", duplicate_examples)

    # 2. Same normalized pair has both SAME and DIFFERENT labels.
    conflicts = []
    for group in pair_groups.values():
        labels = {record["label"] for record in group}
        if "SAME" in labels and "DIFFERENT" in labels:
            conflicts.append(group)

    print("\nConflicting pair groups:", len(conflicts))
    print_section("2. LABEL CONFLICTS", conflicts)

    # 3. Exact directed duplicates separately from reversed duplicates.
    directed_groups = defaultdict(list)
    for record in records:
        directed = (
            normalize_text(record["a"]),
            normalize_text(record["b"]),
        )
        directed_groups[directed].append(record)

    directed_duplicates = [
        group for group in directed_groups.values()
        if len(group) > 1
    ]

    reversed_only = []
    for group in duplicate_groups:
        directed_forms = {
            (
                normalize_text(record["a"]),
                normalize_text(record["b"]),
            )
            for record in group
        }
        if len(directed_forms) > 1:
            reversed_only.append(group)

    print("\nDirected duplicate groups:", len(directed_duplicates))
    print("Groups containing both pair orders:", len(reversed_only))
    print_section("3. PAIRS FOUND IN BOTH ORDERS", reversed_only)

    # 4. Label distribution by dataset.
    per_file = defaultdict(Counter)
    for record in records:
        per_file[record["file"]][record["label"]] += 1

    print("\n" + "=" * 76)
    print("4. LABEL COUNTS BY DATASET")
    print("=" * 76)

    for filename in TRAINING_FILES:
        print(f"{filename}: {dict(per_file[filename])}")

    # 5. Repeated sentence frequency.
    sentence_groups = defaultdict(list)
    for record in records:
        sentence_groups[normalize_text(record["a"])].append((record, "A"))
        sentence_groups[normalize_text(record["b"])].append((record, "B"))

    repeated_sentences = [
        (sentence, occurrences)
        for sentence, occurrences in sentence_groups.items()
        if len(occurrences) > 1
    ]
    repeated_sentences.sort(
        key=lambda item: (-len(item[1]), item[0])
    )

    print("\n" + "=" * 76)
    print("5. MOST REPEATED SENTENCES")
    print("=" * 76)

    if not repeated_sentences:
        print("No repeated normalized sentences.")
    else:
        for sentence, occurrences in repeated_sentences[:20]:
            print(f"\nCount: {len(occurrences)} | {sentence}")
            for record, side in occurrences[:5]:
                print(
                    f"  {record['file']}:{record['line']} "
                    f"side={side} label={record['label']}"
                )

    # 6. Category-specific view, only as a rough keyword diagnostic.
    keywords = {
        "RAM_MEMORY": [
            "ram", "memory", "main memory", "working storage",
            "temporary data", "temporarily stores",
            "temporarily holds",
        ],
        "DISPLAY_MONITOR": [
            "display", "monitor", "screen", "visual information",
            "visual output",
        ],
        "KEYBOARD_INPUT": [
            "keyboard", "input device", "user input",
            "enter information", "enter text",
        ],
    }

    print("\n" + "=" * 76)
    print("6. CATEGORY LABEL COUNTS (KEYWORD APPROXIMATION)")
    print("=" * 76)

    for category, words in keywords.items():
        matches = []
        for record in records:
            text = f"{record['a']} {record['b']}".casefold()
            if any(word in text for word in words):
                matches.append(record)

        print(f"\n{category}: {len(matches)} pair records")
        print("  Labels:", dict(Counter(r["label"] for r in matches)))

    print("\n" + "=" * 76)
    print("DIAGNOSTIC COMPLETE")
    print("Findings are clues, not proof of the model's failure cause.")
    print("No files were changed.")
    print("=" * 76)


if __name__ == "__main__":
    main()
