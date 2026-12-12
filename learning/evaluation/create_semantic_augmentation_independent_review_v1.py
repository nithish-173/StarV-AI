import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "learning" / "dataset" / "semantic_augmentation_proposal_v1_revised.jsonl"
OUT = ROOT / "learning" / "dataset" / "semantic_augmentation_independent_review_v1.json"

if not SOURCE.exists():
    raise FileNotFoundError(f"Proposal not found: {SOURCE}")
if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUT}")

recommendations = {
    "manual_cpu_synonym_001": {
        "recommended_label": "SAME",
        "confidence": "HIGH",
        "rationale": "CPU and processor refer to the same kind of component in this sentence; both statements describe instruction execution.",
        "caveat": "Language-based review, not an external ground-truth test.",
    },
    "manual_ram_synonym_001": {
        "recommended_label": "SAME",
        "confidence": "HIGH",
        "rationale": "Both statements describe RAM/main memory temporarily storing data.",
        "caveat": "Main memory and RAM are treated as equivalent in this context.",
    },
    "manual_os_narrowed_001": {
        "recommended_label": "SAME",
        "confidence": "MEDIUM",
        "rationale": "The sentences have the same subject and describe closely related hardware-resource functions.",
        "caveat": "Managing and controlling are related but not always interchangeable verbs.",
    },
    "manual_hard_negative_001": {
        "recommended_label": "DIFFERENT",
        "confidence": "HIGH",
        "rationale": "The display's visual-output function differs from the keyboard's user-input function.",
        "caveat": "The statements concern different primary functions; this does not mean the devices can never be used together.",
    },
    "manual_cpu_synonym_001_reversed": {
        "recommended_label": "SAME",
        "confidence": "HIGH",
        "rationale": "This reverses the CPU/processor candidate; reversing order does not change the intended relation.",
        "caveat": "Derived from the original candidate; not an independent semantic example.",
    },
    "manual_ram_synonym_001_reversed": {
        "recommended_label": "SAME",
        "confidence": "HIGH",
        "rationale": "This reverses the RAM/main-memory candidate; reversing order does not change the intended relation.",
        "caveat": "Derived from the original candidate; not an independent semantic example.",
    },
    "manual_os_narrowed_001_reversed": {
        "recommended_label": "SAME",
        "confidence": "MEDIUM",
        "rationale": "This reverses the narrowed operating-system paraphrase candidate.",
        "caveat": "Derived from the original candidate and inherits the manage/control wording limitation.",
    },
}

source_records = [
    json.loads(line)
    for line in SOURCE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

report = {
    "review_version": "v1",
    "source_proposal": str(SOURCE.relative_to(ROOT)),
    "review_method": "Language and computer-science context review; no external ground-truth evaluation.",
    "training_approved": False,
    "independent_ground_truth_verified": False,
    "records": [],
}

for item in source_records:
    pair_id = item["source_pair_id"]
    if pair_id not in recommendations:
        raise ValueError(f"Missing review recommendation for {pair_id}")

    rec = recommendations[pair_id]
    report["records"].append({
        "source_pair_id": pair_id,
        "sentence_a": item["sentence_a"],
        "sentence_b": item["sentence_b"],
        "proposed_label": item["label"],
        **rec,
        "label_matches_recommendation": item["label"] == rec["recommended_label"],
        "augmentation_type": item["augmentation_type"],
        "derived_from": item.get("derived_from"),
    })

assert len(report["records"]) == 7
assert len({r["source_pair_id"] for r in report["records"]}) == 7

OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

print("Independent review report created:", OUT)
print("Reviewed records:", len(report["records"]))
print("Recommended SAME:", sum(r["recommended_label"] == "SAME" for r in report["records"]))
print("Recommended DIFFERENT:", sum(r["recommended_label"] == "DIFFERENT" for r in report["records"]))
print("Training approved:", report["training_approved"])
print("Independent ground truth verified:", report["independent_ground_truth_verified"])
print("Proposal modified: NO")
print("Approval manifest modified: NO")
print("Training data modified: NO")
print("Checkpoints modified: NO")
