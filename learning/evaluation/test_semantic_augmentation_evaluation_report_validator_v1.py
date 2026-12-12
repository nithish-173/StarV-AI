import hashlib
import json
from collections import Counter
from pathlib import Path

from learning.evaluation.semantic_augmentation_evaluation_report_validator_v1 import (
    BENCHMARK_REL,
    EXPECTED_ARTIFACT_PATHS,
    validate_report,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_fixture(root):
    benchmark_path = root / BENCHMARK_REL
    benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    factors = [
        "KNOWN_BASELINE", "UNSEEN_ENTITY", "UNSEEN_RELATION",
        "SEEN_ENTITY_UNSEEN_RELATION", "UNSEEN_ENTITY_SEEN_RELATION",
        "BOTH_UNSEEN", "REVERSED", "DIFFERENT_CONTROL",
    ]
    records = []
    for factor in factors:
        for index in range(6):
            i = len(records)
            records.append({
                "id": f"record_{i:02d}",
                "category": ["CPU", "DISPLAY", "RAM", "KEYBOARD", "SSD", "OS"][i % 6],
                "factor": factor,
                "sentence_a": f"sentence A {i}",
                "sentence_b": f"sentence B {i}",
                "label": 1,
            })
    benchmark_path.write_text("BENCHMARK = " + repr(records) + "\n", encoding="utf-8")

    artifacts = {}
    for key in ("base_checkpoint", "base_vocabulary", "candidate_checkpoint", "candidate_vocabulary"):
        path = root / EXPECTED_ARTIFACT_PATHS[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(("synthetic fixture: " + key).encode())
        artifacts[key] = {"path": path.relative_to(root).as_posix(), "sha256": sha(path)}

    baseline_records = []
    candidate_records = []
    for index, record in enumerate(records):
        baseline_prediction = 0 if index == 0 else 1
        candidate_prediction = 1
        baseline_records.append({
            **record, "predicted": baseline_prediction,
            "probability_same": 0.2 if index == 0 else 0.8,
            "correct": baseline_prediction == record["label"],
        })
        candidate_records.append({
            **record, "predicted": candidate_prediction,
            "probability_same": 0.8, "correct": True,
        })

    def summary(items):
        return {
            "total": len(items),
            "correct": sum(item["correct"] for item in items),
            "factor_correct": {
                factor: sum(item["correct"] for item in items if item["factor"] == factor)
                for factor in sorted(factors)
            },
        }

    report = {
        "report_version": 1,
        "experiment_id": "semantic_augmentation_experiment_v1",
        "evaluation_only": True,
        "training_performed": False,
        "training_approved": False,
        "promotion_approved": False,
        "decision_threshold": 0.5,
        "benchmark": {
            "path": BENCHMARK_REL.as_posix(),
            "sha256": sha(benchmark_path),
            "record_count": 48,
            "factor_counts": {factor: 6 for factor in sorted(factors)},
        },
        "artifacts": artifacts,
        "baseline": {"records": baseline_records, "summary": summary(baseline_records)},
        "candidate": {"records": candidate_records, "summary": summary(candidate_records)},
        "changed_prediction_review": {
            "status": "COMPLETE",
            "records": [{
                "id": "record_00", "reviewer": "synthetic reviewer",
                "decision": "reviewed", "rationale": "synthetic test fixture",
            }],
        },
    }
    return report, root


def test_valid_synthetic_report_passes(tmp_path):
    report, root = make_fixture(tmp_path)
    assert validate_report(report, root) == []


def test_changed_prediction_must_be_reviewed(tmp_path):
    report, root = make_fixture(tmp_path)
    report["changed_prediction_review"]["records"] = []
    assert any("match changed prediction IDs" in error for error in validate_report(report, root))


def test_candidate_must_improve_overall(tmp_path):
    report, root = make_fixture(tmp_path)
    report["candidate"]["records"] = report["baseline"]["records"]
    report["candidate"]["summary"] = report["baseline"]["summary"]
    assert any("strictly more correct" in error for error in validate_report(report, root))


def test_artifact_hash_mismatch_fails(tmp_path):
    report, root = make_fixture(tmp_path)
    report["artifacts"]["base_checkpoint"]["sha256"] = "0" * 64
    assert any("hash mismatch" in error for error in validate_report(report, root))


def test_benchmark_hash_mismatch_fails(tmp_path):
    report, root = make_fixture(tmp_path)
    report["benchmark"]["sha256"] = "0" * 64
    assert any("Benchmark metadata mismatch: sha256" in error for error in validate_report(report, root))


def test_training_or_promotion_approval_cannot_be_claimed(tmp_path):
    report, root = make_fixture(tmp_path)
    report["training_approved"] = True
    report["promotion_approved"] = True
    errors = validate_report(report, root)
    assert any("training_approved" in error for error in errors)
    assert any("promotion_approved" in error for error in errors)

def _refresh_synthetic_summary(result):
    records = result["records"]
    factors = sorted({item["factor"] for item in records})
    result["summary"] = {
        "total": len(records),
        "correct": sum(item["correct"] is True for item in records),
        "factor_correct": {
            factor: sum(
                item["correct"] is True
                for item in records if item["factor"] == factor
            )
            for factor in factors
        },
    }


def _refresh_synthetic_review(report):
    baseline = {item["id"]: item for item in report["baseline"]["records"]}
    candidate = {item["id"]: item for item in report["candidate"]["records"]}
    changed_ids = sorted(
        item_id for item_id in baseline
        if baseline[item_id]["predicted"] != candidate[item_id]["predicted"]
    )
    report["changed_prediction_review"] = {
        "status": "COMPLETE",
        "records": [
            {
                "id": item_id,
                "reviewer": "synthetic reviewer",
                "decision": "reviewed",
                "rationale": "synthetic regression-test fixture",
            }
            for item_id in changed_ids
        ],
    }


def test_candidate_factor_regression_limit_is_enforced(tmp_path):
    report, root = make_fixture(tmp_path)

    # Make two candidate predictions wrong in one factor.
    target = [
        item for item in report["candidate"]["records"]
        if item["factor"] == "UNSEEN_ENTITY"
    ][:2]
    for item in target:
        item["predicted"] = 0
        item["probability_same"] = 0.2
        item["correct"] = False

    # Lower baseline accuracy elsewhere so overall improvement still holds.
    baseline_target = [
        item for item in report["baseline"]["records"]
        if item["factor"] == "DIFFERENT_CONTROL"
    ]
    for item in baseline_target:
        item["predicted"] = 0
        item["probability_same"] = 0.2
        item["correct"] = False

    _refresh_synthetic_summary(report["baseline"])
    _refresh_synthetic_summary(report["candidate"])
    _refresh_synthetic_review(report)

    errors = validate_report(report, root)
    assert any(
        "regresses by more than one correct prediction for factor UNSEEN_ENTITY"
        in error
        for error in errors
    )


def test_missing_benchmark_record_fails(tmp_path):
    report, root = make_fixture(tmp_path)
    report["candidate"]["records"].pop()

    errors = validate_report(report, root)
    assert any(
        "candidate must contain each benchmark record exactly once" in error
        for error in errors
    )


def test_unexpected_review_id_fails(tmp_path):
    report, root = make_fixture(tmp_path)
    report["changed_prediction_review"]["records"].append({
        "id": "not_a_benchmark_record",
        "reviewer": "synthetic reviewer",
        "decision": "reviewed",
        "rationale": "intentionally unexpected ID",
    })

    errors = validate_report(report, root)
    assert any(
        "Review entries must match changed prediction IDs exactly" in error
        for error in errors
    )


def test_baseline_artifact_path_must_be_exact(tmp_path):
    report, root = make_fixture(tmp_path)
    report["artifacts"]["base_checkpoint"]["path"] = "fixtures/alternate_baseline.bin"
    alternate = root / "fixtures" / "alternate_baseline.bin"
    alternate.parent.mkdir(parents=True, exist_ok=True)
    alternate.write_bytes(b"synthetic alternate baseline")
    report["artifacts"]["base_checkpoint"]["sha256"] = sha(alternate)

    errors = validate_report(report, root)
    assert "Artifact path mismatch: base_checkpoint." in errors


def test_candidate_artifact_path_must_be_exact(tmp_path):
    report, root = make_fixture(tmp_path)
    report["artifacts"]["candidate_checkpoint"]["path"] = "fixtures/alternate_candidate.bin"
    alternate = root / "fixtures" / "alternate_candidate.bin"
    alternate.parent.mkdir(parents=True, exist_ok=True)
    alternate.write_bytes(b"synthetic alternate candidate")
    report["artifacts"]["candidate_checkpoint"]["sha256"] = sha(alternate)

    errors = validate_report(report, root)
    assert "Artifact path mismatch: candidate_checkpoint." in errors
