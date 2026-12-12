import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "learning" / "dataset"

PROPOSAL = DATA / "semantic_augmentation_proposal_v1_revised.jsonl"
MANIFEST = DATA / "semantic_augmentation_approval_manifest_v1.json"
REVIEW = DATA / "semantic_augmentation_independent_review_v1.json"

OUTPUT = DATA / "semantic_augmentation_experimental_v1.jsonl"
REPORT = DATA / "semantic_augmentation_experimental_v1_preparation_report.json"

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

def main():
    if not PROPOSAL.exists() or not MANIFEST.exists() or not REVIEW.exists():
        raise FileNotFoundError("Required proposal, manifest, or review file is missing.")

    # Refuse to overwrite any existing experimental output.
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError(
            "Experimental output already exists. Nothing overwritten."
        )

    proposal = read_jsonl(PROPOSAL)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    review = json.loads(REVIEW.read_text(encoding="utf-8"))

    p = {r["source_pair_id"]: r for r in proposal}
    m = {r["source_pair_id"]: r for r in manifest["records"]}
    v = {r["source_pair_id"]: r for r in review["records"]}

    if not (len(p) == len(m) == len(v) == 7):
        raise ValueError("Expected exactly seven matching records.")
    if not (set(p) == set(m) == set(v)):
        raise ValueError("Candidate IDs do not match across artifacts.")
    if manifest.get("training_approved") is not False:
        raise ValueError("Unexpected manifest approval state.")
    if review.get("training_approved") is not False:
        raise ValueError("Unexpected review approval state.")

    records = []
    for source_id, candidate in p.items():
        manifest_record = m[source_id]
        review_record = v[source_id]

        if candidate["label"] != review_record["recommended_label"]:
            raise ValueError(f"Label disagreement: {source_id}")
        if manifest_record["review_decision"] != "PROVISIONALLY_ACCEPT":
            raise ValueError(f"Candidate lacks provisional review: {source_id}")

        records.append({
            "example_id": source_id,
            "sentence_a": candidate["sentence_a"],
            "sentence_b": candidate["sentence_b"],
            "label": candidate["label"],
            "augmentation_type": candidate["augmentation_type"],
            "derived_from": candidate.get("derived_from"),
            "review_confidence": review_record["confidence"],
            "review_caveat": review_record["caveat"],
            "status": "EXPERIMENTAL_CANDIDATE_NOT_TRAINING_APPROVED",
        })

    same_count = sum(r["label"] == "SAME" for r in records)
    different_count = sum(r["label"] == "DIFFERENT" for r in records)
    if same_count != 6 or different_count != 1:
        raise ValueError("Unexpected class counts.")

    report = {
        "dataset_version": "semantic_augmentation_experimental_v1",
        "records": len(records),
        "same": same_count,
        "different": different_count,
        "source_artifacts_validated": True,
        "training_approved": False,
        "independent_ground_truth_verified": False,
        "reversed_pairs_are_derived_examples": True,
        "purpose": "Isolated experimental candidate dataset; not yet approved for training.",
    }

    # Exclusive-create mode prevents overwriting either destination.
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    with REPORT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")

    # Read-back checks.
    saved = read_jsonl(OUTPUT)
    saved_report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert len(saved) == 7
    assert len({r["example_id"] for r in saved}) == 7
    assert saved_report["training_approved"] is False

    print("Experimental candidate dataset created:", OUTPUT)
    print("Preparation report created:", REPORT)
    print("Records:", len(saved))
    print("SAME:", sum(r["label"] == "SAME" for r in saved))
    print("DIFFERENT:", sum(r["label"] == "DIFFERENT" for r in saved))
    print("Training approved: NO")
    print("Training performed: NO")
    print("Existing datasets modified: NO")
    print("Checkpoints modified: NO")

if __name__ == "__main__":
    main()
