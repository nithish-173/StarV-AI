from learning.evaluation.validate_semantic_augmentation_experiment_v1 import (
    output_path_alignment_errors,
)


def make_config():
    paths = [
        "ai_core/semantic_augmentation_experiment_v1.pt",
        "ai_core/semantic_augmentation_experiment_v1_vocabulary.json",
        "learning/training/semantic_augmentation_experiment_v1_report.json",
        "learning/evaluation/semantic_augmentation_experiment_v1_evaluation.json",
    ]
    plan = {
        "planned_outputs": {
            "checkpoint": paths[0],
            "vocabulary": paths[1],
            "training_report": paths[2],
            "evaluation_report": paths[3],
        }
    }
    spec = {"output_paths": paths.copy()}
    scaffold = "\n".join(paths)
    return plan, spec, scaffold


def test_matching_plan_spec_and_scaffold_paths_pass():
    plan, spec, scaffold = make_config()
    assert output_path_alignment_errors(plan, spec, scaffold) == []


def test_plan_spec_path_mismatch_fails():
    plan, spec, scaffold = make_config()
    plan["planned_outputs"]["evaluation_report"] = "learning/evaluation/other_report.json"
    errors = output_path_alignment_errors(plan, spec, scaffold)
    assert any("do not match specification" in error for error in errors)


def test_missing_scaffold_output_path_fails():
    plan, spec, scaffold = make_config()
    scaffold = scaffold.replace(
        "learning/evaluation/semantic_augmentation_experiment_v1_evaluation.json",
        "",
    )
    errors = output_path_alignment_errors(plan, spec, scaffold)
    assert any("Scaffold does not declare planned output path" in error for error in errors)
