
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

MAX_SENTENCES = 40
MAX_CONTEXTS_PER_SENTENCE = 12


def normalize_text(text):
    return " ".join(text.casefold().split())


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


def load_records():
    records = []

    for filename in TRAINING_FILES:
        path = DATASET_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Required training dataset not found: {path}"
            )

        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {filename}, line {line_number}: {exc}"
                    ) from exc

                pair = None

                for key_a, key_b in PAIR_KEYS:
                    if (
                        isinstance(record.get(key_a), str)
                        and isinstance(record.get(key_b), str)
                    ):
                        pair = (record[key_a].strip(), record[key_b].strip())
                        break

                if pair is None:
                    continue

                records.append({
                    "file": filename,
                    "line": line_number,
                    "a": pair[0],
                    "b": pair[1],
                    "label": normalize_label(record.get("label")),
                })

    return records


def build_sentence_contexts(records):
    contexts = defaultdict(list)

    for record in records:
        sentence_a = normalize_text(record["a"])
        sentence_b = normalize_text(record["b"])

        contexts[sentence_a].append({
            "sentence": record["a"],
            "other": record["b"],
            "other_normalized": sentence_b,
            "label": record["label"],
            "side": "A",
            "file": record["file"],
            "line": record["line"],
        })

        contexts[sentence_b].append({
            "sentence": record["b"],
            "other": record["a"],
            "other_normalized": sentence_a,
            "label": record["label"],
            "side": "B",
            "file": record["file"],
            "line": record["line"],
        })

    return contexts


def find_category(text):
    text = text.casefold()

    categories = {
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

    matches = [
        category
        for category, keywords in categories.items()
        if any(keyword in text for keyword in keywords)
    ]

    return ", ".join(matches) if matches else "OTHER / UNCLASSIFIED"


def main():
    print("=" * 76)
    print("REPEATED SENTENCE CONTEXT DIAGNOSTIC — READ ONLY")
    print("=" * 76)
    print("Project:", ROOT)
    print("Sources: V7.5 training datasets only")
    print("Protected benchmarks excluded.")
    print("No training or file modification.")
    print()

    records = load_records()
    valid_records = [
        record for record in records
        if record["label"] in {"SAME", "DIFFERENT"}
    ]

    print("Loaded pair records:", len(records))
    print("Valid labeled pairs:", len(valid_records))
    print(
        "Label counts:",
        dict(Counter(record["label"] for record in valid_records))
    )

    contexts = build_sentence_contexts(valid_records)

    mixed_sentences = []
    for normalized_sentence, occurrences in contexts.items():
        labels = {item["label"] for item in occurrences}

        if {"SAME", "DIFFERENT"}.issubset(labels):
            mixed_sentences.append({
                "normalized": normalized_sentence,
                "occurrences": occurrences,
                "labels": labels,
                "count": len(occurrences),
            })

    mixed_sentences.sort(
        key=lambda item: (
            -item["count"],
            item["normalized"],
        )
    )

    print("\n" + "=" * 76)
    print("1. SENTENCES USED WITH BOTH LABELS")
    print("=" * 76)
    print("Mixed-label sentence count:", len(mixed_sentences))

    label_pattern_counts = Counter()
    category_pattern_counts = Counter()

    for item in mixed_sentences:
        occurrences = item["occurrences"]
        counts = Counter(entry["label"] for entry in occurrences)
        category = find_category(item["normalized"])

        label_pattern_counts[
            (counts["SAME"], counts["DIFFERENT"])
        ] += 1

        category_pattern_counts[(category, "MIXED_LABEL")] += 1

    print("\nMixed-label occurrence patterns:")
    for pattern, count in label_pattern_counts.most_common():
        print(
            f"  SAME occurrences={pattern[0]}, "
            f"DIFFERENT occurrences={pattern[1]}: "
            f"{count} sentence(s)"
        )

    for item in mixed_sentences[:MAX_SENTENCES]:
        occurrences = item["occurrences"]
        counts = Counter(entry["label"] for entry in occurrences)

        print("\n" + "-" * 76)
        print("Sentence:", occurrences[0]["sentence"])
        print("Category:", find_category(item["normalized"]))
        print("Occurrences:", len(occurrences))
        print("Label counts:", dict(counts))

        for label in ("SAME", "DIFFERENT"):
            selected = [
                entry for entry in occurrences
                if entry["label"] == label
            ]

            if not selected:
                continue

            print(f"\n  {label} contexts:")
            for entry in selected[:MAX_CONTEXTS_PER_SENTENCE]:
                print(
                    f"    {entry['file']}:{entry['line']} "
                    f"(side {entry['side']})"
                )
                print(f"      Other sentence: {entry['other']}")

    print("\n" + "=" * 76)
    print("2. CATEGORY SUMMARY")
    print("=" * 76)

    category_summary = defaultdict(Counter)

    for item in mixed_sentences:
        category = find_category(item["normalized"])
        counts = Counter(
            entry["label"] for entry in item["occurrences"]
        )

        category_summary[category]["mixed_sentences"] += 1
        category_summary[category]["SAME_occurrences"] += counts["SAME"]
        category_summary[category]["DIFFERENT_occurrences"] += (
            counts["DIFFERENT"]
        )

    for category, counts in sorted(category_summary.items()):
        print(f"\n{category}")
        for key, value in counts.items():
            print(f"  {key}: {value}")

    print("\n" + "=" * 76)
    print("3. REPEATED SENTENCES WITH ONLY ONE LABEL")
    print("=" * 76)

    one_label_repeats = []

    for normalized_sentence, occurrences in contexts.items():
        if len(occurrences) < 2:
            continue

        labels = {entry["label"] for entry in occurrences}
        if len(labels) == 1:
            one_label_repeats.append(
                (normalized_sentence, occurrences, next(iter(labels)))
            )

    one_label_repeats.sort(
        key=lambda item: (-len(item[1]), item[0])
    )

    print("Repeated sentences with one label only:", len(one_label_repeats))

    for sentence, occurrences, label in one_label_repeats[:20]:
        print(
            f"\n[{label}] occurrences={len(occurrences)} "
            f"sentence={sentence}"
        )

    print("\n" + "=" * 76)
    print("DIAGNOSTIC COMPLETE")
    print("Mixed labels are not automatically incorrect labels.")
    print("Pair meaning depends on both sentences.")
    print("No files were changed.")
    print("=" * 76)


if __name__ == "__main__":
    main()
