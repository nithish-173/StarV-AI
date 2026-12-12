import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "learning" / "dataset" / "semantic_augmentation_proposal_v1_revised.jsonl"

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUT}")

candidates = [
    {
        "source_pair_id": "manual_cpu_synonym_001",
        "sentence_a": "The processor executes instructions.",
        "sentence_b": "The CPU executes instructions.",
        "label": "SAME",
        "reason": "Processor and CPU refer to the same entity in this context.",
        "augmentation_type": "synonym_equivalence",
        "review_status": "PROPOSED_KEEP",
    },
    {
        "source_pair_id": "manual_ram_synonym_001",
        "sentence_a": "Main memory temporarily stores data.",
        "sentence_b": "RAM temporarily stores data.",
        "label": "SAME",
        "reason": "Both describe temporary data storage by RAM/main memory.",
        "augmentation_type": "synonym_equivalence",
        "review_status": "PROPOSED_KEEP",
    },
    {
        "source_pair_id": "manual_os_narrowed_001",
        "sentence_a": "The operating system manages hardware resources.",
        "sentence_b": "The operating system controls hardware resources.",
        "label": "SAME",
        "reason": "Same subject and closely equivalent action in this context.",
        "augmentation_type": "narrowed_paraphrase",
        "review_status": "PROPOSED_REVISED",
    },
    {
        "source_pair_id": "manual_hard_negative_001",
        "sentence_a": "The display presents visual information.",
        "sentence_b": "The keyboard accepts user input.",
        "label": "DIFFERENT",
        "reason": "The statements describe different primary functions.",
        "augmentation_type": "hard_negative",
        "review_status": "PROPOSED_KEEP",
    },
]

for item in list(candidates):
    if item["label"] == "SAME":
        candidates.append({
            "source_pair_id": item["source_pair_id"] + "_reversed",
            "sentence_a": item["sentence_b"],
            "sentence_b": item["sentence_a"],
            "label": "SAME",
            "reason": "Reversed sentence order; preserve the source label.",
            "augmentation_type": "reversed_pair",
            "derived_from": item["source_pair_id"],
            "review_status": "PROPOSED_KEEP",
        })

with OUT.open("x", encoding="utf-8", newline="\n") as stream:
    for item in candidates:
        stream.write(json.dumps(item, ensure_ascii=False) + "\n")

loaded = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()]
assert len(loaded) == 7
assert len({x["source_pair_id"] for x in loaded}) == 7
assert sum(x["label"] == "SAME" for x in loaded) == 6
assert sum(x["label"] == "DIFFERENT" for x in loaded) == 1

print("Revised proposal created:", OUT)
print("Records:", len(loaded))
print("SAME:", sum(x["label"] == "SAME" for x in loaded))
print("DIFFERENT:", sum(x["label"] == "DIFFERENT" for x in loaded))
print("Review status: PROPOSAL ONLY; NOT APPROVED FOR TRAINING")
print("Original proposal modified: NO")
print("Training performed: NO")
print("Checkpoints modified: NO")
