import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "learning" / "training" / "semantic_augmentation_experiment_v1_plan.json"

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUT}")

plan = {
    "experiment_id": "semantic_augmentation_experiment_v1",
    "purpose": "Isolated diagnostic experiment for semantic equivalence and sentence-order robustness.",
    "status": "PLAN_ONLY_NOT_APPROVED",
    "training_approved": False,
    "starting_checkpoint": "ai_core/semantic_pair_transformer_v7_5.pt",
    "starting_vocabulary": "ai_core/semantic_pair_transformer_v7_5_vocabulary.json",
    "base_training_datasets": [
        "learning/dataset/semantic_pairs.jsonl",
        "learning/dataset/paraphrase_pairs.jsonl",
        "learning/dataset/semantic_targeted_v3_pairs.jsonl",
        "learning/dataset/semantic_positive_augmentation_v7_1.jsonl",
        "learning/dataset/semantic_targeted_v7_2_pairs.jsonl",
        "learning/dataset/semantic_entity_generalization_v7_4.jsonl",
        "learning/dataset/semantic_relation_equivalence_v7_5.jsonl",
        "learning/dataset/semantic_expansion_v1_approved.jsonl"
    ],
    "experimental_additions": [
        "learning/dataset/semantic_augmentation_experimental_v1.jsonl"
    ],
    "protected_benchmark": {
        "path": "learning/evaluation/semantic_controlled_factor_benchmark_v7_5.py",
        "use": "evaluation_only",
        "training_use_allowed": False,
        "records_may_be_modified": False
    },
    "planned_outputs": {
        "checkpoint": "ai_core/semantic_augmentation_experiment_v1.pt",
        "vocabulary": "ai_core/semantic_augmentation_experiment_v1_vocabulary.json",
        "training_report": "learning/training/semantic_augmentation_experiment_v1_report.json",
        "evaluation_report": "learning/evaluation/semantic_augmentation_experiment_v1_evaluation.json"
    },
    "proposed_training_settings": {
        "seed": 42,
        "epochs": 1,
        "batch_size": 16,
        "learning_rate": 0.000001,
        "device": "cpu",
        "max_sequence_length": 256,
        "class_sampling": "review_before_training",
        "note": "Proposed conservative settings; not executed or validated."
    },
    "safety_constraints": [
        "Never overwrite the V7.5 champion checkpoint or vocabulary.",
        "Never load the protected benchmark into training.",
        "Refuse to overwrite existing experiment outputs.",
        "Keep original training datasets unchanged.",
        "Record dataset provenance and deduplication decisions.",
        "Do not claim improvement without benchmark evaluation and comparison."
    ],
    "known_limitations": [
        "Only seven experimental candidates are available.",
        "Three reversed pairs are derived from original SAME pairs.",
        "The OS paraphrase is context-dependent.",
        "The protected benchmark is small and must remain evaluation-only."
    ],
    "training_performed": False,
    "checkpoints_modified": False
}

OUT.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
loaded = json.loads(OUT.read_text(encoding="utf-8"))

assert loaded["training_approved"] is False
assert loaded["training_performed"] is False
assert loaded["protected_benchmark"]["training_use_allowed"] is False
assert len(loaded["base_training_datasets"]) == 8

print("Plan created:", OUT)
print("Base datasets:", len(loaded["base_training_datasets"]))
print("Experimental additions:", len(loaded["experimental_additions"]))
print("Training approved:", loaded["training_approved"])
print("Training performed:", loaded["training_performed"])
print("Checkpoints modified:", loaded["checkpoints_modified"])
