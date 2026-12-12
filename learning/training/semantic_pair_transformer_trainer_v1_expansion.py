
"""Separate Personal-AI V1 expansion trainer. Never run until preflight is reviewed."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "learning" / "dataset"
CORE = ROOT / "ai_core"

BASE_FILES = [
    "semantic_pairs.jsonl",
    "paraphrase_pairs.jsonl",
    "semantic_targeted_v3_pairs.jsonl",
    "semantic_positive_augmentation_v7_1.jsonl",
    "semantic_targeted_v7_2_pairs.jsonl",
    "semantic_entity_generalization_v7_4.jsonl",
    "semantic_relation_equivalence_v7_5.jsonl",
]

EXPANSION_FILE = "semantic_expansion_v1_approved.jsonl"

BASE_MODEL = CORE / "semantic_pair_transformer_v7_5.pt"
BASE_VOCAB = CORE / "semantic_pair_transformer_v7_5_vocabulary.json"

OUT_MODEL = CORE / "semantic_pair_transformer_v1_expansion.pt"
OUT_VOCAB = (
    CORE / "semantic_pair_transformer_v1_expansion_vocabulary.json"
)

REPORT = (
    ROOT
    / "learning"
    / "training"
    / "semantic_pair_transformer_v1_expansion_preflight.json"
)

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# FIELD EXTRACTION
# ============================================================

def get(row, keys):
    """Return the first present field from a list of possible names."""
    for key in keys:
        if key in row:
            return row[key]
    return None


# ============================================================
# LABEL VALIDATION
# ============================================================

def label_value(value, source, line):
    """
    Normalize labels to:
        1 = SAME
        0 = DIFFERENT
    """

    if isinstance(value, bool):
        return int(value)

    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)

    if isinstance(value, str):
        key = value.strip().upper()

        labels = {
            "1": 1,
            "TRUE": 1,
            "SAME": 1,
            "EQUIVALENT": 1,
            "POSITIVE": 1,

            "0": 0,
            "FALSE": 0,
            "DIFFERENT": 0,
            "NOT_SAME": 0,
            "NON_EQUIVALENT": 0,
            "NEGATIVE": 0,
        }

        if key in labels:
            return labels[key]

    raise ValueError(
        f"{source}:{line}: unsupported label {value!r}"
    )


# ============================================================
# JSONL DATASET LOADING
# ============================================================

def load_file(filename):
    """Load and validate one JSONL dataset without modifying it."""

    path = DATA / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset missing: {path}"
        )

    records = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{filename}:{line_number}: invalid JSON: {error}"
                ) from error

            if not isinstance(row, dict):
                raise ValueError(
                    f"{filename}:{line_number}: row must be a JSON object"
                )

            text_a = get(
                row,
                (
                    "text_a",
                    "sentence1",
                    "sentence_1",
                    "text1",
                    "premise",
                    "left",
                    "text_1",
                    "input_a",
                    "sentence_a",
                    "text",
                    "sentence",
                    "input",
                ),
            )

            text_b = get(
                row,
                (
                    "text_b",
                    "sentence2",
                    "sentence_2",
                    "text2",
                    "hypothesis",
                    "right",
                    "text_2",
                    "input_b",
                    "sentence_b",
                    "paraphrase",
                    "candidate",
                    "pair_text",
                ),
            )

            # Only recognized label fields are used here.
            raw_label = get(
                row,
                (
                    "label",
                    "same",
                    "is_same",
                    "is_equivalent",
                    "target_label",
                    "similar",
                ),
            )

            if not isinstance(text_a, str) or not text_a.strip():
                raise ValueError(
                    f"{filename}:{line_number}: missing first text"
                )

            if not isinstance(text_b, str) or not text_b.strip():
                raise ValueError(
                    f"{filename}:{line_number}: missing second text"
                )

            if raw_label is None:
                raise ValueError(
                    f"{filename}:{line_number}: missing label"
                )

            records.append(
                {
                    "text_a": text_a.strip(),
                    "text_b": text_b.strip(),
                    "label": label_value(
                        raw_label,
                        filename,
                        line_number,
                    ),
                    "source": filename,
                    "line": line_number,
                }
            )

    if not records:
        raise ValueError(
            f"{filename}: no records found"
        )

    return records


# ============================================================
# DUPLICATE AND CONFLICT AUDIT
# ============================================================

def pair_key(row):
    """Canonicalize an unordered sentence pair for duplicate checks."""

    text_a = " ".join(row["text_a"].casefold().split())
    text_b = " ".join(row["text_b"].casefold().split())

    return tuple(sorted((text_a, text_b)))


def audit(records):
    """Report class balance, duplicate pairs, and label conflicts."""

    counts = Counter(row["label"] for row in records)

    if not counts[0] or not counts[1]:
        raise ValueError(
            f"Both labels are required; counts={dict(counts)}"
        )

    grouped_pairs = defaultdict(list)

    for row in records:
        grouped_pairs[pair_key(row)].append(row)

    duplicates = []
    conflicts = []

    for pair, items in grouped_pairs.items():

        if len(items) <= 1:
            continue

        entry = {
            "pair": list(pair),
            "count": len(items),
            "labels": sorted(
                {item["label"] for item in items}
            ),
            "sources": [
                f'{item["source"]}:{item["line"]}'
                for item in items
            ],
        }

        duplicates.append(entry)

        if len(entry["labels"]) > 1:
            conflicts.append(entry)

    return {
        "total_records": len(records),

        "SAME": counts[1],
        "DIFFERENT": counts[0],

        "unique_unordered_pairs": len(grouped_pairs),

        "duplicate_groups": len(duplicates),

        "duplicate_extra_rows": sum(
            item["count"] - 1
            for item in duplicates
        ),

        "conflicting_pair_groups": len(conflicts),

        "duplicate_details": duplicates,
        "conflict_details": conflicts,

        "source_counts": dict(
            Counter(item["source"] for item in records)
        ),

        "protected_benchmark_loaded": False,
    }


# ============================================================
# PREFLIGHT
# ============================================================

def main():

    random.seed(SEED)
    torch.manual_seed(SEED)

    print("=" * 68)
    print("PERSONAL-AI — V1 EXPANSION PREFLIGHT")
    print("=" * 68)

    # Never overwrite an existing experiment artifact.
    for path in (OUT_MODEL, OUT_VOCAB, REPORT):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing artifact: {path}"
            )

    # Check that the intended starting artifacts exist.
    for path in (BASE_MODEL, BASE_VOCAB):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required V7.5 artifact missing: {path}"
            )

    # Load only the seven base datasets and approved V1 expansion.
    records = []

    filenames = BASE_FILES + [EXPANSION_FILE]

    for filename in filenames:
        print(f"Reading: {filename}")
        records.extend(load_file(filename))

    # Audit the combined data.
    report = audit(records)

    print()
    print("Dataset files:", len(filenames))
    print("Total records:", report["total_records"])
    print("SAME:", report["SAME"])
    print("DIFFERENT:", report["DIFFERENT"])
    print("Unique unordered pairs:", report["unique_unordered_pairs"])
    print("Duplicate groups:", report["duplicate_groups"])
    print("Duplicate extra rows:", report["duplicate_extra_rows"])
    print(
        "Conflicting-label pair groups:",
        report["conflicting_pair_groups"],
    )

    print()
    print("Source counts:")

    for source, count in report["source_counts"].items():
        print(f"  {source}: {count}")

    print()
    print("Device available:", DEVICE)
    print("Protected benchmark loaded: NO")
    print("Existing model checkpoints modified: NO")

    # Save a report for review.
    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print()
    print("Preflight report saved to:")
    print(REPORT)

    # Conflicting labels must be resolved before training.
    if report["conflicting_pair_groups"]:
        raise ValueError(
            "PREFLIGHT FAILED: conflicting labels detected. "
            "Review the report before proceeding."
        )

    print()
    print("PREFLIGHT COMPLETED.")
    print("No model weights were loaded, trained, or saved.")
    print("Review this report before enabling the training phase.")
    print("=" * 68)


if __name__ == "__main__":
    main()
