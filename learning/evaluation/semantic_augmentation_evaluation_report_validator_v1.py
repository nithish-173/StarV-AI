import ast
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_REL = Path("learning/evaluation/semantic_controlled_factor_benchmark_v7_5.py")
EXPECTED_FACTORS = {
    "KNOWN_BASELINE", "UNSEEN_ENTITY", "UNSEEN_RELATION",
    "SEEN_ENTITY_UNSEEN_RELATION", "UNSEEN_ENTITY_SEEN_RELATION",
    "BOTH_UNSEEN", "REVERSED", "DIFFERENT_CONTROL",
}
ARTIFACT_KEYS = (
    "base_checkpoint", "base_vocabulary",
    "candidate_checkpoint", "candidate_vocabulary",
)
EXPECTED_ARTIFACT_PATHS = {
    "base_checkpoint": Path("ai_core/semantic_pair_transformer_v7_5.pt"),
    "base_vocabulary": Path("ai_core/semantic_pair_transformer_v7_5_vocabulary.json"),
    "candidate_checkpoint": Path("ai_core/semantic_augmentation_experiment_v1.pt"),
    "candidate_vocabulary": Path("ai_core/semantic_augmentation_experiment_v1_vocabulary.json"),
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_static_benchmark(path):
    """Read the literal BENCHMARK list via AST; never import or execute it."""
    path = Path(path)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    value = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "BENCHMARK"
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            break
    if not isinstance(value, list):
        raise ValueError("Benchmark must contain a literal BENCHMARK list.")
    return value


def _summary_errors(name, result, expected_records, factors):
    errors = []
    if not isinstance(result, dict):
        return [f"{name} result must be an object."]
    records = result.get("records")
    summary = result.get("summary")
    if not isinstance(records, list):
        return [f"{name}.records must be a list."]
    if not isinstance(summary, dict):
        return [f"{name}.summary must be an object."]

    expected_by_id = {item["id"]: item for item in expected_records}
    actual_ids = [item.get("id") for item in records if isinstance(item, dict)]
    if len(records) != len(expected_records) or set(actual_ids) != set(expected_by_id) or len(actual_ids) != len(set(actual_ids)):
        errors.append(f"{name} must contain each benchmark record exactly once.")
        return errors

    correct_count = 0
    factor_correct = Counter()
    for item in records:
        if not isinstance(item, dict):
            errors.append(f"{name} contains a non-object record.")
            continue
        expected = expected_by_id[item["id"]]
        for key in ("category", "factor", "label", "sentence_a", "sentence_b"):
            if item.get(key) != expected.get(key):
                errors.append(f"{name} record {item['id']} has mismatched {key}.")
        predicted = item.get("predicted")
        probability = item.get("probability_same")
        if predicted not in (0, 1) or isinstance(predicted, bool):
            errors.append(f"{name} record {item['id']} has invalid predicted label.")
            continue
        if not isinstance(probability, (int, float)) or isinstance(probability, bool) or not math.isfinite(probability) or not 0 <= probability <= 1:
            errors.append(f"{name} record {item['id']} has invalid probability.")
            continue
        is_correct = predicted == expected["label"]
        if item.get("correct") is not is_correct:
            errors.append(f"{name} record {item['id']} has inconsistent correctness.")
        correct_count += int(is_correct)
        factor_correct[expected["factor"]] += int(is_correct)

    if summary.get("total") != len(expected_records):
        errors.append(f"{name}.summary.total is incorrect.")
    if summary.get("correct") != correct_count:
        errors.append(f"{name}.summary.correct is incorrect.")
    if summary.get("factor_correct") != {factor: factor_correct[factor] for factor in sorted(factors)}:
        errors.append(f"{name}.summary.factor_correct is inconsistent.")
    return errors


def validate_report(report, project_root=ROOT):
    """Return validation errors; an empty list means schema/acceptance checks pass."""
    root = Path(project_root)
    errors = []
    if not isinstance(report, dict):
        return ["Report must be a JSON object."]

    required_flags = {
        "report_version": 1,
        "experiment_id": "semantic_augmentation_experiment_v1",
        "evaluation_only": True,
        "training_performed": False,
        "training_approved": False,
        "promotion_approved": False,
        "decision_threshold": 0.5,
    }
    for key, expected in required_flags.items():
        if report.get(key) != expected or (
            isinstance(expected, bool) and report.get(key) is not expected
        ):
            errors.append(f"Invalid or missing report field: {key}.")

    benchmark_path = root / BENCHMARK_REL
    if not benchmark_path.is_file():
        return errors + ["Protected benchmark source is missing."]
    try:
        benchmark_records = read_static_benchmark(benchmark_path)
    except Exception as exc:
        return errors + [f"Cannot parse static benchmark: {exc}"]

    ids = [item.get("id") for item in benchmark_records if isinstance(item, dict)]
    factors = Counter(item.get("factor") for item in benchmark_records if isinstance(item, dict))
    expected_factor_counts = {factor: 6 for factor in sorted(EXPECTED_FACTORS)}
    if len(benchmark_records) != 48 or len(ids) != 48 or len(set(ids)) != 48:
        errors.append("Protected benchmark must have 48 unique records.")
    if set(factors) != EXPECTED_FACTORS or dict(factors) != expected_factor_counts:
        errors.append("Protected benchmark factor distribution differs from policy.")

    meta = report.get("benchmark")
    if not isinstance(meta, dict):
        errors.append("benchmark metadata must be an object.")
    else:
        expected_meta = {
            "path": BENCHMARK_REL.as_posix(),
            "sha256": sha256_file(benchmark_path),
            "record_count": 48,
            "factor_counts": expected_factor_counts,
        }
        for key, value in expected_meta.items():
            if meta.get(key) != value:
                errors.append(f"Benchmark metadata mismatch: {key}.")

    artifacts = report.get("artifacts")
    if not isinstance(artifacts, dict):
        errors.append("artifacts must be an object.")
    else:
        for key in ARTIFACT_KEYS:
            item = artifacts.get(key)
            if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not isinstance(item.get("sha256"), str):
                errors.append(f"Missing artifact path/hash: {key}.")
                continue
            expected_path = EXPECTED_ARTIFACT_PATHS[key].as_posix()
            if item["path"].replace("\\\\", "/") != expected_path:
                errors.append(f"Artifact path mismatch: {key}.")
                continue
            path = root / EXPECTED_ARTIFACT_PATHS[key]
            if not path.is_file():
                errors.append(f"Artifact file missing: {key}.")
            elif sha256_file(path) != item["sha256"]:
                errors.append(f"Artifact hash mismatch: {key}.")

    if len(benchmark_records) == 48 and set(factors) == EXPECTED_FACTORS:
        errors.extend(_summary_errors("baseline", report.get("baseline"), benchmark_records, EXPECTED_FACTORS))
        errors.extend(_summary_errors("candidate", report.get("candidate"), benchmark_records, EXPECTED_FACTORS))

        baseline = report.get("baseline")
        candidate = report.get("candidate")
        if isinstance(baseline, dict) and isinstance(candidate, dict):
            br = baseline.get("records")
            cr = candidate.get("records")
            if isinstance(br, list) and isinstance(cr, list):
                bmap = {item.get("id"): item for item in br if isinstance(item, dict)}
                cmap = {item.get("id"): item for item in cr if isinstance(item, dict)}
                if set(bmap) == set(ids) and set(cmap) == set(ids):
                    if isinstance(baseline.get("summary"), dict) and isinstance(candidate.get("summary"), dict):
                        if candidate["summary"].get("correct", -1) <= baseline["summary"].get("correct", -1):
                            errors.append("Candidate must have strictly more correct predictions overall.")
                        for factor in EXPECTED_FACTORS:
                            bcount = sum(1 for item in br if item.get("factor") == factor and item.get("correct") is True)
                            ccount = sum(1 for item in cr if item.get("factor") == factor and item.get("correct") is True)
                            if ccount < bcount - 1:
                                errors.append(f"Candidate regresses by more than one correct prediction for factor {factor}.")

                    changed = {
                        item_id for item_id in ids
                        if bmap[item_id].get("predicted") != cmap[item_id].get("predicted")
                    }
                    review = report.get("changed_prediction_review")
                    if not isinstance(review, dict) or review.get("status") != "COMPLETE":
                        errors.append("Changed-prediction review must be marked COMPLETE.")
                    else:
                        review_records = review.get("records")
                        if not isinstance(review_records, list):
                            errors.append("Changed-prediction review records must be a list.")
                        else:
                            reviewed_ids = [item.get("id") for item in review_records if isinstance(item, dict)]
                            if len(reviewed_ids) != len(review_records) or len(reviewed_ids) != len(set(reviewed_ids)) or set(reviewed_ids) != changed:
                                errors.append("Review entries must match changed prediction IDs exactly.")
                            for item in review_records:
                                if not isinstance(item, dict) or not all(
                                    isinstance(item.get(field), str) and item[field].strip()
                                    for field in ("reviewer", "decision", "rationale")
                                ):
                                    errors.append("Each changed prediction needs reviewer, decision, and rationale.")
    return errors


def main():
    report_path = ROOT / "learning/evaluation/semantic_augmentation_experiment_v1_evaluation.json"
    if not report_path.is_file():
        raise SystemExit(f"Report not found: {report_path}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"Invalid report JSON: {exc}")
    errors = validate_report(report)
    if errors:
        print("Evaluation report validation: FAIL")
        for error in errors:
            print("-", error)
        raise SystemExit(1)
    print("Evaluation report schema and acceptance checks: PASS")
    print("This validator is read-only; it does not run the benchmark or approve promotion.")


if __name__ == "__main__":
    main()