import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "learning" / "evaluation" / "semantic_augmentation_experiment_v1_normalization_preview.json"

SOURCES = [
    "learning/dataset/semantic_pairs.jsonl",
    "learning/dataset/paraphrase_pairs.jsonl",
    "learning/dataset/semantic_targeted_v3_pairs.jsonl",
    "learning/dataset/semantic_positive_augmentation_v7_1.jsonl",
    "learning/dataset/semantic_targeted_v7_2_pairs.jsonl",
    "learning/dataset/semantic_entity_generalization_v7_4.jsonl",
    "learning/dataset/semantic_relation_equivalence_v7_5.jsonl",
    "learning/dataset/semantic_expansion_v1_approved.jsonl",
    "learning/dataset/semantic_augmentation_experimental_v1_corrected.jsonl",
]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def normalize_label(value):
    if value in (1, "1", True):
        return 1
    if value in (0, "0", False):
        return 0
    if isinstance(value, str):
        label = value.strip().upper()
        if label == "SAME":
            return 1
        if label == "DIFFERENT":
            return 0
    raise ValueError(f"Unsupported label: {value!r}")

def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")

    normalized = []
    issues = []
    source_counts = {}
    original_hashes = {}

    for relative in SOURCES:
        path = ROOT / relative
        if not path.is_file():
            issues.append({"file": relative, "issue": "FILE_NOT_FOUND"})
            continue

        original_hashes[relative] = digest(path)
        count = 0
        label_counts = Counter()

        with path.open("r", encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                count += 1
                try:
                    record = json.loads(line)
                    text_a = record.get("text_a", record.get("sentence_a"))
                    text_b = record.get("text_b", record.get("sentence_b"))

                    if not isinstance(text_a, str) or not text_a.strip():
                        raise ValueError("Missing or empty text_a/sentence_a")
                    if not isinstance(text_b, str) or not text_b.strip():
                        raise ValueError("Missing or empty text_b/sentence_b")

                    label = normalize_label(record.get("label"))
                    label_counts[label] += 1

                    normalized.append({
                        "source_file": relative,
                        "source_line": line_number,
                        "source_id": record.get("id", record.get("example_id")),
                        "text_a": text_a.strip(),
                        "text_b": text_b.strip(),
                        "label": label,
                    })
                except Exception as exc:
                    issues.append({
                        "file": relative,
                        "line": line_number,
                        "issue": str(exc),
                    })

        source_counts[relative] = {
            "records_read": count,
            "normalized_records": sum(
                item["source_file"] == relative for item in normalized
            ),
            "labels": dict(label_counts),
        }

    pair_labels = defaultdict(set)
    pair_counts = Counter()

    for item in normalized:
        key = tuple(sorted((item["text_a"].casefold(), item["text_b"].casefold())))
        pair_labels[key].add(item["label"])
        pair_counts[key] += 1

    duplicate_pair_groups = sum(n > 1 for n in pair_counts.values())
    conflicting_pairs = sum(len(labels) > 1 for labels in pair_labels.values())

    # Recheck source hashes before producing the preview.
    hashes_unchanged = all(
        digest(ROOT / relative) == old_hash
        for relative, old_hash in original_hashes.items()
    )

    report = {
        "status": "PREVIEW_ONLY_NOT_TRAINING_APPROVED",
        "training_approved": False,
        "training_performed": False,
        "source_files_modified": False,
        "source_hashes_unchanged": hashes_unchanged,
        "source_count": len(SOURCES),
        "records_normalized": len(normalized),
        "normalized_label_counts": dict(Counter(
            str(item["label"]) for item in normalized
        )),
        "per_source": source_counts,
        "structural_or_label_issues": issues,
        "unique_unordered_sentence_pairs": len(pair_labels),
        "duplicate_pair_groups": duplicate_pair_groups,
        "conflicting_label_pair_groups": conflicting_pairs,
        "protected_benchmark_loaded": False,
        "normalized_records": normalized,
    }

    OUTPUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("Preview report created:", OUTPUT)
    print("Sources:", len(SOURCES))
    print("Normalized records:", len(normalized))
    print("Labels (1=SAME, 0=DIFFERENT):", report["normalized_label_counts"])
    print("Structural/label issues:", len(issues))
    print("Duplicate pair groups:", duplicate_pair_groups)
    print("Conflicting label groups:", conflicting_pairs)
    print("Source hashes unchanged:", hashes_unchanged)
    print("Training approved:", report["training_approved"])
    print("Training performed:", report["training_performed"])
    print("Benchmark loaded:", report["protected_benchmark_loaded"])

    if issues:
        print("\nFirst issues:")
        for issue in issues[:10]:
            print(json.dumps(issue, ensure_ascii=False))

if __name__ == "__main__":
    main()

