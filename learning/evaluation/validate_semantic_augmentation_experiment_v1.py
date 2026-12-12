import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "learning" / "dataset"
CORE = ROOT / "ai_core"

BASE_FILES = [
    "semantic_pairs.jsonl",
    "paraphrase_pairs.jsonl",
    "semantic_targeted_v3_pairs.jsonl",
    "semantic_positive_augmentation_v7_1.jsonl",
    "semantic_targeted_v7_2_pairs.jsonl",
    "semantic_entity_generalization_v7_4.jsonl",
    "semantic_relation_equivalence_v7_5.jsonl",
    "semantic_expansion_v1_approved.jsonl",
]

EXPERIMENTAL = DATA / "semantic_augmentation_experimental_v1_corrected.jsonl"
MANIFEST = DATA / "semantic_augmentation_approval_manifest_v1.json"
REVIEW = DATA / "semantic_augmentation_independent_review_v1.json"
PLAN = ROOT / "learning" / "training" / "semantic_augmentation_experiment_v1_plan.json"
SPEC = ROOT / "learning" / "training" / "semantic_augmentation_classifier_only_experiment_v1_spec.json"
SCAFFOLD = ROOT / "learning" / "training" / "semantic_augmentation_classifier_only_experiment_v1.py"
PREVIEW = ROOT / "learning" / "evaluation" / "semantic_augmentation_experiment_v1_normalization_preview.json"
CHECKPOINT = CORE / "semantic_pair_transformer_v7_5.pt"
VOCABULARY = CORE / "semantic_pair_transformer_v7_5_vocabulary.json"
BENCHMARK = ROOT / "learning" / "evaluation" / "semantic_controlled_factor_benchmark_v7_5.py"

OUTPUTS = [
    CORE / "semantic_augmentation_experiment_v1.pt",
    CORE / "semantic_augmentation_experiment_v1_vocabulary.json",
    ROOT / "learning" / "training" / "semantic_augmentation_experiment_v1_report.json",
    ROOT / "learning" / "evaluation" / "semantic_augmentation_experiment_v1_evaluation.json",
]

def read_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)

def output_path_alignment_errors(plan, spec, scaffold_text):
    """Check planned output paths without executing the scaffold."""
    errors = []
    keys = ("checkpoint", "vocabulary", "training_report", "evaluation_report")
    planned = plan.get("planned_outputs")
    declared = spec.get("output_paths")

    if not isinstance(planned, dict):
        return ["Plan planned_outputs must be an object."]
    if not isinstance(declared, list):
        return ["Specification output_paths must be a list."]

    planned_paths = []
    for key in keys:
        value = planned.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"Plan output path missing or invalid: {key}.")
        else:
            planned_paths.append(value.replace("\\", "/"))

    declared_paths = [
        value.replace("\\", "/")
        for value in declared if isinstance(value, str)
    ]
    if len(declared_paths) != len(declared):
        errors.append("Specification output_paths contains a non-string entry.")
    if planned_paths != declared_paths:
        errors.append("Plan planned_outputs do not match specification output_paths.")

    normalized_scaffold = scaffold_text.replace("\\", "/")
    for path in planned_paths:
        if path not in normalized_scaffold:
            errors.append(f"Scaffold does not declare planned output path: {path}.")
    return errors

def main():
    checks = []

    def check(name, condition, detail=""):
        checks.append((name, bool(condition), detail))

    for filename in BASE_FILES:
        path = DATA / filename
        check(f"Base dataset exists: {filename}", path.is_file())

    check("Experimental dataset exists", EXPERIMENTAL.is_file())
    check("Approval manifest exists", MANIFEST.is_file())
    check("Independent review exists", REVIEW.is_file())
    check("Experiment plan exists", PLAN.is_file())
    check("Experiment specification exists", SPEC.is_file())
    check("Normalization preview exists", PREVIEW.is_file())
    check("V7.5 checkpoint exists", CHECKPOINT.is_file())
    check("V7.5 vocabulary exists", VOCABULARY.is_file())
    check("Protected benchmark exists", BENCHMARK.is_file())

    json_data = {}
    for name, path in [
        ("manifest", MANIFEST),
        ("review", REVIEW),
        ("plan", PLAN),
        ("spec", SPEC),
        ("preview", PREVIEW),
    ]:
        if path.is_file():
            try:
                json_data[name] = read_json(path)
                check(f"Valid JSON: {name}", True)
            except Exception as exc:
                check(f"Valid JSON: {name}", False, str(exc))

    if "manifest" in json_data:
        manifest = json_data["manifest"]
        check(
            "Manifest not training-approved",
            manifest.get("training_approved") is False,
        )

    if "review" in json_data:
        review = json_data["review"]
        check(
            "Independent review not training-approved",
            review.get("training_approved") is False,
        )
        check(
            "Review does not claim verified ground truth",
            review.get("independent_ground_truth_verified") is False,
        )

    expected_dataset = "learning/dataset/semantic_augmentation_experimental_v1_corrected.jsonl"

    if "plan" in json_data:
        plan = json_data["plan"]
        check("Plan not training-approved", plan.get("training_approved") is False)
        check("Plan has not performed training", plan.get("training_performed") is False)
        check(
            "Plan uses corrected experimental dataset",
            expected_dataset in plan.get("experimental_additions", []),
        )

    if "spec" in json_data:
        spec = json_data["spec"]
        check("Specification not training-approved", spec.get("training_approved") is False)
        check("Specification says training not performed", spec.get("training_performed") is False)
        check(
            "Specification includes corrected experimental dataset",
            expected_dataset in spec.get("training_datasets", []),
        )
        check(
            "Benchmark training disabled in specification",
            spec.get("protected_benchmark", {}).get("training_use_allowed") is False,
        )
        check(
            "Specification refuses output overwrites",
            spec.get("output_protection", {}).get("refuse_existing_outputs") is True,
        )

    if "plan" in json_data and "spec" in json_data:
        try:
            if not SCAFFOLD.is_file():
                raise FileNotFoundError(f"Experiment scaffold missing: {SCAFFOLD}")
            scaffold_text = SCAFFOLD.read_text(encoding="utf-8")
            alignment_errors = output_path_alignment_errors(
                json_data["plan"], json_data["spec"], scaffold_text
            )
            check(
                "Plan, specification, and scaffold output paths align",
                not alignment_errors,
                "; ".join(alignment_errors),
            )
        except Exception as exc:
            check(
                "Plan, specification, and scaffold output paths align",
                False,
                str(exc),
            )

    if "preview" in json_data:
        preview = json_data["preview"]
        check("Preview source hashes unchanged", preview.get("source_hashes_unchanged") is True)
        check("Preview has no training approval", preview.get("training_approved") is False)
        check("Preview did not train", preview.get("training_performed") is False)

    if EXPERIMENTAL.is_file():
        try:
            with EXPERIMENTAL.open("r", encoding="utf-8-sig") as file:
                records = [json.loads(line) for line in file if line.strip()]

            check("Experimental dataset has 7 records", len(records) == 7)

            ids = [record.get("id") for record in records]
            check(
                "Experimental IDs are non-empty strings",
                all(isinstance(value, str) and value.strip() for value in ids),
            )
            check(
                "Experimental IDs are unique",
                len(set(ids)) == len(ids),
            )
            check(
                "Experimental sentence fields are non-empty",
                all(
                    isinstance(record.get("sentence_a"), str)
                    and record["sentence_a"].strip()
                    and isinstance(record.get("sentence_b"), str)
                    and record["sentence_b"].strip()
                    for record in records
                ),
            )
            check(
                "All experimental records remain unapproved candidates",
                all(
                    record.get("status") == "EXPERIMENTAL_CANDIDATE_NOT_TRAINING_APPROVED"
                    for record in records
                ),
            )
            check(
                "Experimental labels are valid",
                all(record.get("label") in (0, 1, "SAME", "DIFFERENT") for record in records),
            )
        except Exception as exc:
            check("Experimental dataset parses correctly", False, str(exc))


    # Validate the experiment-specific preview and its corrected source mapping.
    if "preview" in json_data:
        preview = json_data["preview"]
        expected_source = expected_dataset
        original_source = "learning/dataset/semantic_augmentation_experimental_v1.jsonl"
        per_source = preview.get("per_source", {})
        source_info = per_source.get(expected_source, {})

        check(
            "Preview includes corrected experimental dataset",
            expected_source in per_source,
        )
        check(
            "Preview excludes original experimental dataset",
            original_source not in per_source,
        )
        check(
            "Preview normalized exactly 7 corrected records",
            source_info.get("records_read") == 7
            and source_info.get("normalized_records") == 7,
        )
        check(
            "Preview has no structural or label issues",
            preview.get("structural_or_label_issues") == [],
        )
        check(
            "Protected benchmark not loaded in preview",
            preview.get("protected_benchmark_loaded") is False,
        )

        normalized = preview.get("normalized_records", [])
        corrected_preview_records = [
            item for item in normalized
            if item.get("source_file") == expected_source
        ]
        check(
            "Preview contains 7 normalized corrected-source records",
            len(corrected_preview_records) == 7,
        )

    # Approval metadata must remain explicitly unapproved and record-aligned.
    if "manifest" in json_data:
        manifest = json_data["manifest"]
        manifest_records = manifest.get("records", [])
        check(
            "Manifest ground truth remains unverified",
            manifest.get("independent_ground_truth_verified") is False,
        )
        check(
            "Manifest decisions remain provisional",
            len(manifest_records) == 7
            and all(r.get("review_decision") == "PROVISIONALLY_ACCEPT"
                    for r in manifest_records),
        )

    if "review" in json_data and "manifest" in json_data and EXPERIMENTAL.is_file():
        review = json_data["review"]
        manifest = json_data["manifest"]
        review_records = review.get("records", [])
        manifest_records = manifest.get("records", [])

        manifest_ids = [r.get("source_pair_id") for r in manifest_records]
        review_ids = [r.get("source_pair_id") for r in review_records]

        with EXPERIMENTAL.open("r", encoding="utf-8-sig") as file:
            corrected_records = [json.loads(line) for line in file if line.strip()]

        dataset_ids = [
            r.get("id", r.get("example_id"))
            for r in corrected_records
        ]

        check(
            "Manifest and review contain the same seven source IDs",
            len(manifest_ids) == 7
            and len(review_ids) == 7
            and sorted(manifest_ids) == sorted(review_ids),
        )
        check(
            "Manifest IDs align with corrected dataset IDs",
            len(dataset_ids) == 7
            and all(isinstance(value, str) and value.strip()
                    for value in dataset_ids)
            and sorted(dataset_ids) == sorted(manifest_ids),
        )
        check(
            "Review recommendations match proposed labels",
            len(review_records) == 7
            and all(r.get("label_matches_recommendation") is True
                    and r.get("proposed_label") == r.get("recommended_label")
                    for r in review_records),
        )
        check(
            "Review remains unapproved and ground truth unverified",
            review.get("training_approved") is False
            and review.get("independent_ground_truth_verified") is False,
        )

    available_outputs = [path for path in OUTPUTS if path.exists()]
    check(
        "All experiment output paths are unused",
        not available_outputs,
        "; ".join(str(path.relative_to(ROOT)) for path in available_outputs),
    )

    print("\n=== Semantic Augmentation Experiment V1 Preflight ===")
    for name, passed, detail in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
        if detail:
            print(f"       {detail}")

    failed = [name for name, passed, _ in checks if not passed]
    print(f"\nChecks: {len(checks) - len(failed)}/{len(checks)} passed")
    print("Training performed: NO")
    print("Checkpoint writes: NO")
    print("This validator is read-only; it does not approve training.")

    if failed:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
