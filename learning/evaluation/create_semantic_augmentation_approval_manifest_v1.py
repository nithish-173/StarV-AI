import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "learning" / "dataset" / "semantic_augmentation_proposal_v1_revised.jsonl"
OUT = ROOT / "learning" / "dataset" / "semantic_augmentation_approval_manifest_v1.json"

if not SOURCE.exists():
    raise FileNotFoundError(f"Revised proposal not found: {SOURCE}")
if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUT}")

records = [
    json.loads(line)
    for line in SOURCE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

decisions = {
    "manual_cpu_synonym_001": (
        "PROVISIONALLY_ACCEPT",
        "CPU and processor refer to the same entity in this context."
    ),
    "manual_ram_synonym_001": (
        "PROVISIONALLY_ACCEPT",
        "RAM and main memory describe the same temporary-storage function here."
    ),
    "manual_os_narrowed_001": (
        "PROVISIONALLY_ACCEPT",
        "Same subject and closely related actions; retain as a contextual paraphrase candidate."
    ),
    "manual_hard_negative_001": (
        "PROVISIONALLY_ACCEPT",
        "Display output and keyboard input describe different primary functions."
    ),
    "manual_cpu_synonym_001_reversed": (
        "PROVISIONALLY_ACCEPT",
        "Reversed order of the CPU/processor SAME candidate."
    ),
    "manual_ram_synonym_001_reversed": (
        "PROVISIONALLY_ACCEPT",
        "Reversed order of the RAM/main-memory SAME candidate."
    ),
    "manual_os_narrowed_001_reversed": (
        "PROVISIONALLY_ACCEPT",
        "Reversed order of the narrowed operating-system paraphrase candidate."
    ),
}

manifest = {
    "manifest_version": "v1",
    "source_proposal": str(SOURCE.relative_to(ROOT)),
    "purpose": "Track candidate review decisions without merging candidates into training data.",
    "training_approved": False,
    "independent_ground_truth_verified": False,
    "records": [],
}

for record in records:
    pair_id = record["source_pair_id"]
    if pair_id not in decisions:
        raise ValueError(f"No review decision defined for: {pair_id}")

    decision, rationale = decisions[pair_id]
    manifest["records"].append({
        "source_pair_id": pair_id,
        "sentence_a": record["sentence_a"],
        "sentence_b": record["sentence_b"],
        "proposed_label": record["label"],
        "review_decision": decision,
        "review_rationale": rationale,
        "augmentation_type": record["augmentation_type"],
        "derived_from": record.get("derived_from"),
    })

assert len(manifest["records"]) == 7
assert len({r["source_pair_id"] for r in manifest["records"]}) == 7

OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

print("Approval manifest created:", OUT)
print("Reviewed records:", len(manifest["records"]))
print("Provisionally accepted:", sum(r["review_decision"] == "PROVISIONALLY_ACCEPT" for r in manifest["records"]))
print("Training approved:", manifest["training_approved"])
print("Independent ground truth verified:", manifest["independent_ground_truth_verified"])
print("Proposal modified: NO")
print("Training data modified: NO")
print("Checkpoints modified: NO")
