import json
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "learning/evaluation/semantic_dataset_normalization_v1_preview.json"
OUTPUT = ROOT / "learning/evaluation/semantic_duplicate_groups_v1_review.json"

if not SOURCE.is_file():
    raise FileNotFoundError(SOURCE)
if OUTPUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")

data = json.loads(SOURCE.read_text(encoding="utf-8"))
groups = defaultdict(list)

for record in data["normalized_records"]:
    a = record["text_a"].strip().casefold()
    b = record["text_b"].strip().casefold()
    groups[tuple(sorted((a, b)))].append(record)

reviews = []
for pair, records in groups.items():
    if len(records) < 2:
        continue

    labels = sorted({r["label"] for r in records})
    sources = sorted({r["source_file"] for r in records})
    experimental = [
        r for r in records
        if "semantic_augmentation_experimental_v1.jsonl" in r["source_file"]
    ]
    existing = [r for r in records if r not in experimental]
    label_counts = dict(Counter(str(r["label"]) for r in records))

    if len(labels) > 1:
        classification = "LABEL_CONFLICT_REQUIRES_MANUAL_REVIEW"
    elif experimental and existing:
        classification = "EXPERIMENTAL_PAIR_OVERLAPS_EXISTING_COVERAGE"
    elif experimental and len(experimental) > 1:
        classification = "EXPERIMENTAL_ORIGINAL_AND_REVERSED_PAIR"
    else:
        classification = "REPEATED_PAIR_IN_EXISTING_DATASETS"

    reviews.append({
        "sentence_pair_unordered": list(pair),
        "record_count": len(records),
        "label_counts": label_counts,
        "source_files": sources,
        "classification": classification,
        "records": [
            {
                "source_file": r["source_file"],
                "source_line": r["source_line"],
                "source_id": r["source_id"],
                "label": r["label"],
                "text_a": r["text_a"],
                "text_b": r["text_b"]
            }
            for r in records
        ],
        "automatic_removal_authorized": False
    })

report = {
    "status": "REVIEW_ONLY",
    "training_approved": False,
    "source_datasets_modified": False,
    "automatic_deduplication_performed": False,
    "duplicate_group_count": len(reviews),
    "conflicting_groups": sum(
        "CONFLICT" in item["classification"] for item in reviews
    ),
    "groups": reviews
}

OUTPUT.write_text(
    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8"
)

print("Review report created:", OUTPUT)
print("Duplicate groups:", report["duplicate_group_count"])
print("Conflicting groups:", report["conflicting_groups"])
print("Automatic deduplication:", report["automatic_deduplication_performed"])
print("Training approved:", report["training_approved"])
