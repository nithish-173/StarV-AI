import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "learning" / "dataset" / "semantic_augmentation_proposal_v1.jsonl"

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite existing proposal: {OUT}")

# Proposal only: these are candidates for human review, not approved training data.
candidates = [
    {
        "source_pair_id": "manual_cpu_synonym_001",
        "sentence_a": "The processor executes instructions.",
        "sentence_b": "The CPU executes instructions.",
        "label": "SAME",
        "reason": "CPU/processor entity equivalence; benchmark failure pattern",
        "augmentation_type": "synonym_equivalence",
    },
    {
        "source_pair_id": "manual_ram_synonym_001",
        "sentence_a": "Main memory temporarily stores data.",
        "sentence_b": "RAM temporarily stores data.",
        "label": "SAME",
        "reason": "Main memory/RAM entity equivalence; review exact relation wording",
        "augmentation_type": "synonym_equivalence",
    },
    {
        "source_pair_id": "manual_os_synonym_001",
        "sentence_a": "System software manages hardware.",
        "sentence_b": "The operating system manages hardware.",
        "label": "SAME",
        "reason": "System software/operating system equivalence in this context",
        "augmentation_type": "synonym_equivalence",
    },
    {
        "source_pair_id": "manual_hard_negative_001",
        "sentence_a": "The display presents visual information.",
        "sentence_b": "The keyboard accepts user input.",
        "label": "DIFFERENT",
        "reason": "Different primary functions; hard negative candidate",
        "augmentation_type": "hard_negative",
    },
]

# Reversal candidates are derived only from the manually specified SAME pairs above.
for item in list(candidates):
    if item["label"] != "SAME":
        continue
    candidates.append({
        "source_pair_id": item["source_pair_id"] + "_reversed",
        "sentence_a": item["sentence_b"],
        "sentence_b": item["sentence_a"],
        "label": "SAME",
        "reason": "Reversed order of the source candidate; label should remain SAME",
        "augmentation_type": "reversed_pair",
        "derived_from": item["source_pair_id"],
    })

with OUT.open("x", encoding="utf-8", newline="\n") as stream:
    for item in candidates:
        stream.write(json.dumps(item, ensure_ascii=False) + "\n")

# Read-back validation.
loaded = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()]
assert len(loaded) == len(candidates)
assert all(item["label"] in {"SAME", "DIFFERENT"} for item in loaded)
assert all(item.get("sentence_a") and item.get("sentence_b") for item in loaded)
assert len({item["source_pair_id"] for item in loaded}) == len(loaded)

print("Proposal created:", OUT)
print("Candidate records:", len(loaded))
print("SAME:", sum(x["label"] == "SAME" for x in loaded))
print("DIFFERENT:", sum(x["label"] == "DIFFERENT" for x in loaded))
print("Reversed pairs:", sum(x["augmentation_type"] == "reversed_pair" for x in loaded))
print("Approved for training: NO")
print("Existing datasets modified: NO")
print("Checkpoints modified: NO")
