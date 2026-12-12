import json
from pathlib import Path
from collections import Counter

path = Path("learning/dataset/semantic_expansion_v1_generated.jsonl")
records = [
    json.loads(line)
    for line in path.read_text(encoding="utf-8-sig").splitlines()
    if line.strip()
]

print("Records:", len(records))
print("Label counts:", dict(Counter(r["label"] for r in records)))

# Find identical text pairs with conflicting labels
pair_labels = {}
conflicts = []

for r in records:
    a = " ".join(r["text_a"].lower().split())
    b = " ".join(r["text_b"].lower().split())
    key = tuple(sorted((a, b)))
    label = r["label"]

    if key in pair_labels and pair_labels[key] != label:
        conflicts.append((r["text_a"], r["text_b"]))
    pair_labels[key] = label

print("Conflicting-label pairs:", len(conflicts))

# Show all DIFFERENT pairs for manual review
print("\n=== DIFFERENT PAIRS: REVIEW ===")
for i, r in enumerate(
    (x for x in records if x["label"] == 0), start=1
):
    print(f'{i}. [{r["category"]}] {r["text_a"]} || {r["text_b"]}')