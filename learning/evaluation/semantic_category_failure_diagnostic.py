
from pathlib import Path
import importlib.util
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DIAGNOSTIC_FILE = (
    PROJECT_ROOT
    / "learning"
    / "evaluation"
    / "semantic_v7_5_vs_v7_7_diagnostic.py"
)


def load_diagnostic_module():
    if not DIAGNOSTIC_FILE.is_file():
        raise FileNotFoundError(
            f"Diagnostic file not found: {DIAGNOSTIC_FILE}"
        )

    spec = importlib.util.spec_from_file_location(
        "semantic_v75_v77_source",
        DIAGNOSTIC_FILE,
    )

    if spec is None or spec.loader is None:
        raise ImportError("Unable to load the existing diagnostic.")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def normalize_label(value):
    if isinstance(value, (int, float)):
        return "SAME" if int(value) == 1 else "DIFFERENT"

    value = str(value).strip().upper()

    if value in {"1", "TRUE", "SAME", "EQUIVALENT"}:
        return "SAME"

    if value in {"0", "FALSE", "DIFFERENT", "NOT_SAME"}:
        return "DIFFERENT"

    raise ValueError(f"Unknown label: {value!r}")


def get_expected(example, result):
    # Prefer the evaluator's actual label when available.
    if "actual" in result:
        return normalize_label(result["actual"])

    if "label" in example:
        return normalize_label(example["label"])

    if "expected" in example:
        return normalize_label(example["expected"])

    raise KeyError(
        f"Expected label missing for pair {example.get('id', '?')}"
    )


def convert_records(benchmark, results):
    if len(benchmark) != len(results):
        raise ValueError(
            f"Benchmark count {len(benchmark)} != "
            f"prediction count {len(results)}"
        )

    records = []

    for index, (example, result) in enumerate(
        zip(benchmark, results),
        start=1,
    ):
        if not isinstance(result, dict):
            raise TypeError(
                f"Result #{index} is not a dictionary: "
                f"{type(result).__name__}"
            )

        if "predicted" in result:
            predicted = normalize_label(result["predicted"])
        elif "predicted_label" in result:
            predicted = normalize_label(result["predicted_label"])
        elif "prediction" in result:
            predicted = normalize_label(result["prediction"])
        else:
            raise KeyError(
                f"Prediction missing in result #{index}: "
                f"{list(result.keys())}"
            )

        if "probability_same" in result:
            probability = float(result["probability_same"])
        elif "same_probability" in result:
            probability = float(result["same_probability"])
        else:
            raise KeyError(
                f"P(SAME) missing in result #{index}: "
                f"{list(result.keys())}"
            )

        records.append({
            "id": str(
                result.get(
                    "id",
                    example.get("id", f"pair_{index:03d}"),
                )
            ),
            "category": str(
                result.get(
                    "category",
                    example.get("category", "UNKNOWN"),
                )
            ).upper(),
            "expected": get_expected(example, result),
            "prediction": predicted,
            "probability": probability,
            "text_a": str(
                result.get(
                    "text_a",
                    example.get("text_a", example.get("sentence_a", "")),
                )
            ),
            "text_b": str(
                result.get(
                    "text_b",
                    example.get("text_b", example.get("sentence_b", "")),
                )
            ),
        })

    return records


def summarize(title, records):
    print(f"\n{title}")
    print("-" * len(title))

    if not records:
        print("No matching examples.")
        return

    correct = sum(
        r["prediction"] == r["expected"]
        for r in records
    )

    print(
        f"Overall: {correct}/{len(records)} "
        f"({100 * correct / len(records):.2f}%)"
    )

    for label in ("SAME", "DIFFERENT"):
        group = [
            r for r in records
            if r["expected"] == label
        ]

        if not group:
            continue

        hits = sum(
            r["prediction"] == r["expected"]
            for r in group
        )

        print(
            f"{label}: {hits}/{len(group)} "
            f"({100 * hits / len(group):.2f}%)"
        )

    failures = [
        r for r in records
        if r["prediction"] != r["expected"]
    ]

    print(f"Failures: {len(failures)}")

    for r in failures:
        print(
            f"\n  [{r['id']}] "
            f"expected={r['expected']} "
            f"predicted={r['prediction']} "
            f"P(SAME)={r['probability']:.4f}"
        )
        print(f"    A: {r['text_a']}")
        print(f"    B: {r['text_b']}")


def compare_categories(v75, v77):
    categories = sorted(
        {r["category"] for r in v75}
        | {r["category"] for r in v77}
    )

    print("\n\nCATEGORY COMPARISON")
    print("===================")
    print(
        f"{'CATEGORY':<18} {'V7.5':>15} "
        f"{'V7.7':>15} {'CHANGE':>10}"
    )

    for category in categories:
        old = [r for r in v75 if r["category"] == category]
        new = [r for r in v77 if r["category"] == category]

        old_hits = sum(
            r["prediction"] == r["expected"]
            for r in old
        )
        new_hits = sum(
            r["prediction"] == r["expected"]
            for r in new
        )

        old_acc = 100 * old_hits / len(old) if old else 0.0
        new_acc = 100 * new_hits / len(new) if new else 0.0

        print(
            f"{category:<18} "
            f"{old_hits}/{len(old)} ({old_acc:5.1f}%) "
            f"{new_hits}/{len(new)} ({new_acc:5.1f}%) "
            f"{new_acc - old_acc:+8.1f} pp"
        )

    old_by_id = {r["id"]: r for r in v75}
    new_by_id = {r["id"]: r for r in v77}

    print("\nPAIR-LEVEL REGRESSIONS AND IMPROVEMENTS")
    print("=======================================")

    for pair_id in sorted(old_by_id.keys() & new_by_id.keys()):
        old = old_by_id[pair_id]
        new = new_by_id[pair_id]

        old_correct = old["prediction"] == old["expected"]
        new_correct = new["prediction"] == new["expected"]

        if old_correct == new_correct:
            continue

        status = "REGRESSION" if old_correct else "IMPROVEMENT"

        print(
            f"\n{status}: [{pair_id}] "
            f"{old['category']} / {old['expected']}"
        )
        print(
            f"  V7.5: {old['prediction']} "
            f"(P(SAME)={old['probability']:.4f})"
        )
        print(
            f"  V7.7: {new['prediction']} "
            f"(P(SAME)={new['probability']:.4f})"
        )
        print(f"  A: {old['text_a']}")
        print(f"  B: {old['text_b']}")


def main():
    print("SEMANTIC CATEGORY FAILURE DIAGNOSTIC")
    print("====================================")
    print("Read-only evaluation; no training or data changes.\n")

    module = load_diagnostic_module()
    benchmark = module.BENCHMARK

    # Correct argument order:
    # evaluate_model(benchmark, checkpoint_path, vocabulary_path)
    v75_raw = module.evaluate_model(
        benchmark,
        module.V7_5_CHECKPOINT,
        module.V7_5_VOCABULARY,
    )

    v77_raw = module.evaluate_model(
        benchmark,
        module.V7_7_CHECKPOINT,
        module.V7_7_VOCABULARY,
    )

    v75 = convert_records(benchmark, v75_raw)
    v77 = convert_records(benchmark, v77_raw)

    print(f"Benchmark examples: {len(benchmark)}")

    for category in ("RAM", "DISPLAY", "KEYBOARD"):
        summarize(
            f"V7.5 — {category}",
            [r for r in v75 if category in r["category"]],
        )
        summarize(
            f"V7.7 — {category}",
            [r for r in v77 if category in r["category"]],
        )

    # Compare every DIFFERENT example in the same benchmark.
    different_ids = {
        r["id"] for r in v75
        if r["expected"] == "DIFFERENT"
    }

    summarize(
        "V7.5 — DIFFERENT SEPARATION",
        [
            r for r in v75
            if r["id"] in different_ids
        ],
    )

    summarize(
        "V7.7 — DIFFERENT SEPARATION",
        [
            r for r in v77
            if r["id"] in different_ids
        ],
    )

    compare_categories(v75, v77)

    print("\nDiagnostic complete.")
    print("No model training or dataset modification was performed.")


if __name__ == "__main__":
    main()
