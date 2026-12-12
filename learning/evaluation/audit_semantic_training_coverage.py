import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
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

def normalize_label(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    if isinstance(value, str):
        label = value.strip().upper()
        if label in {"SAME", "EQUIVALENT", "POSITIVE"}:
            return 1
        if label in {"DIFFERENT", "NEGATIVE", "NON_EQUIVALENT"}:
            return 0
    return None

def get_pair(record):
    a = record.get("sentence_a", record.get("text_a", record.get("a")))
    b = record.get("sentence_b", record.get("text_b", record.get("b")))
    return a, b

print("=" * 72)
print("READ-ONLY SEMANTIC TRAINING COVERAGE AUDIT")
print("=" * 72)
print("Training: NO | Checkpoints modified: NO | Dataset files modified: NO")

total = Counter()
all_records = []
missing_files = []

for filename in FILES:
    path = DATA / filename
    if not path.exists():
        missing_files.append(filename)
        print(f"\nMISSING: {filename}")
        continue

    count = Counter()
    parsed = 0
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except Exception as exc:
                print(f"INVALID JSON: {filename}:{line_no}: {exc}")
                continue

            if not isinstance(record, dict):
                print(f"INVALID RECORD: {filename}:{line_no} (not an object)")
                continue

            a, b = get_pair(record)
            label = normalize_label(record.get("label", record.get("relation")))
            parsed += 1
            count["records"] += 1
            if label is None:
                count["unknown_label"] += 1
            else:
                count["SAME" if label == 1 else "DIFFERENT"] += 1
            if not isinstance(a, str) or not isinstance(b, str) or not a.strip() or not b.strip():
                count["missing_text"] += 1
            else:
                all_records.append({
                    "source": filename,
                    "a": a.strip(),
                    "b": b.strip(),
                    "label": label,
                })

    total.update(count)
    print(
        f"\n{filename}: records={count['records']}, "
        f"SAME={count['SAME']}, DIFFERENT={count['DIFFERENT']}, "
        f"unknown_labels={count['unknown_label']}, "
        f"missing_text={count['missing_text']}"
    )

print("\n" + "-" * 72)
print("COVERAGE COUNTS")
print("-" * 72)
print("Valid text pairs:", len(all_records))
print("Exact reverse pairs present (A,B and B,A):")

pair_labels = {}
for r in all_records:
    key = (r["a"].casefold(), r["b"].casefold())
    pair_labels.setdefault(key, set()).add(r["label"])

reverse_pairs = []
seen = set()
for r in all_records:
    a, b = r["a"].casefold(), r["b"].casefold()
    forward, reverse = (a, b), (b, a)
    identity = tuple(sorted((forward, reverse)))
    if a != b and identity not in seen and reverse in pair_labels:
        seen.add(identity)
        reverse_pairs.append((r, reverse))

print("Unique reverse-pair groups:", len(reverse_pairs))
print("Reverse pairs with label conflicts:")
conflicts = 0
for r, reverse in reverse_pairs:
    forward_labels = pair_labels[(r["a"].casefold(), r["b"].casefold())]
    reverse_labels = pair_labels[reverse]
    if forward_labels != reverse_labels:
        conflicts += 1
        print(f"  {r['source']}: {r['a']} || {r['b']}")

print("Reverse-pair label conflicts:", conflicts)

print("\nPotential target examples (exact text matches only):")
targets = [
    ("The processor executes instructions.", "The CPU executes instructions."),
    ("Main memory temporarily stores data.", "RAM temporarily stores data."),
    ("System software manages hardware.", "The operating system manages hardware."),
    ("The display presents visual information.", "The keyboard accepts user input."),
]
normalized_pairs = {
    (r["a"].casefold(), r["b"].casefold()): r
    for r in all_records
}
normalized_pairs.update({
    (r["b"].casefold(), r["a"].casefold()): r
    for r in all_records
})
for a, b in targets:
    record = normalized_pairs.get((a.casefold(), b.casefold()))
    if record:
        print(f"FOUND label={record['label']} source={record['source']}: {a} || {b}")
    else:
        print(f"NOT FOUND exact pair: {a} || {b}")

print("\nMissing expected files:", missing_files if missing_files else "None")
print("Audit complete. No files were written by this script.")
