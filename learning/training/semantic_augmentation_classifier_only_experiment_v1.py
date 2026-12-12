"""
Personal-AI Option A experiment.

This file intentionally does NOT train yet.
It is a guarded scaffold for the separate experimental trainer.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "learning/training/semantic_augmentation_experiment_v1_plan.json"
PREVIEW = ROOT / "learning/evaluation/semantic_augmentation_experiment_v1_normalization_preview.json"

OUTPUT_CHECKPOINT = ROOT / "ai_core/semantic_augmentation_experiment_v1.pt"
OUTPUT_VOCABULARY = ROOT / "ai_core/semantic_augmentation_experiment_v1_vocabulary.json"
OUTPUT_REPORT = ROOT / "learning/training/semantic_augmentation_experiment_v1_report.json"
OUTPUT_EVALUATION_REPORT = ROOT / "learning/evaluation/semantic_augmentation_experiment_v1_evaluation.json"

TRAINING_APPROVED = False


def validate_preconditions():
    if not PLAN.is_file():
        raise FileNotFoundError(f"Experiment plan missing: {PLAN}")
    if not PREVIEW.is_file():
        raise FileNotFoundError(f"Dataset normalization preview missing: {PREVIEW}")

    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    preview = json.loads(PREVIEW.read_text(encoding="utf-8"))

    if plan.get("training_approved") is not False:
        raise RuntimeError("Plan approval state is unexpected; review manually.")
    if preview.get("training_approved") is not False:
        raise RuntimeError("Preview approval state is unexpected; review manually.")

    if preview.get("structural_or_label_issues"):
        raise RuntimeError("Dataset preview contains unresolved issues.")

    if not preview.get("source_hashes_unchanged", False):
        raise RuntimeError("Source dataset hashes are not confirmed unchanged.")

    if OUTPUT_CHECKPOINT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT_CHECKPOINT}")
    if OUTPUT_VOCABULARY.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT_VOCABULARY}")
    if OUTPUT_REPORT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT_REPORT}")

    if OUTPUT_EVALUATION_REPORT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT_EVALUATION_REPORT}")

    return plan, preview


def main():
    plan, preview = validate_preconditions()

    print("Precondition checks: PASS")
    print("Experiment:", plan["experiment_id"])
    print("Normalized records:", preview["records_normalized"])
    print("Training approved:", TRAINING_APPROVED)
    print("Training performed: NO")
    print("Checkpoint writes: NO")
    print()
    print("This is a guarded scaffold only.")
    print("Model loading and optimizer steps are not implemented.")
    print("Do not treat this file as a runnable trainer yet.")


if __name__ == "__main__":
    main()
