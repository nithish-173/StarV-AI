
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "learning" / "evaluation"

V75_PATH = EVAL / "semantic_controlled_factor_benchmark_v7_5.py"
V1_PATH = EVAL / "semantic_controlled_factor_benchmark_v1_classifier_only.py"
OUTPUT = EVAL / "v7_5_vs_v1_classifier_only_corrected.json"


def initialize(path):
    ns = runpy.run_path(str(path), run_name="comparison_import")

    vocabulary = ns["load_vocabulary"]()
    tokenizer = ns["build_tokenizer"](vocabulary)
    model = ns["load_model"](len(vocabulary["token_to_id"]))

    return ns, tokenizer, model


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {OUTPUT}"
        )

    ns75, tok75, model75 = initialize(V75_PATH)
    ns1, tok1, model1 = initialize(V1_PATH)

    b75 = ns75["BENCHMARK"]
    b1 = ns1["BENCHMARK"]

    def signature(r):
        return (
            r["id"], r["sentence_a"], r["sentence_b"],
            int(r["label"]), r["category"], r["factor"]
        )

    if len(b75) != 48 or len(b1) != 48:
        raise ValueError("Expected 48 benchmark records per evaluator.")

    if [signature(r) for r in b75] != [signature(r) for r in b1]:
        raise ValueError("Benchmark records differ; comparison aborted.")

    rows = []

    for index, item in enumerate(b75):
        p75, prob75 = ns75["predict"](
            model75, tok75, item["sentence_a"], item["sentence_b"]
        )
        p1, prob1 = ns1["predict"](
            model1, tok1, item["sentence_a"], item["sentence_b"]
        )

        label = int(item["label"])
        rows.append({
            **item,
            "v7_5_prediction": int(p75),
            "v7_5_probability_same": float(prob75),
            "v7_5_correct": int(p75) == label,
            "v1_prediction": int(p1),
            "v1_probability_same": float(prob1),
            "v1_correct": int(p1) == label,
        })

    def metrics(subset, key):
        correct = sum(row[key] for row in subset)
        total = len(subset)
        return {
            "correct": correct,
            "total": total,
            "accuracy_percent": round(100 * correct / total, 2) if total else None,
        }

    def grouped(field):
        output = {}
        for value in sorted({row[field] for row in rows}):
            subset = [row for row in rows if row[field] == value]
            output[value] = {
                "v7_5": metrics(subset, "v7_5_correct"),
                "v1_classifier_only": metrics(subset, "v1_correct"),
            }
        return output

    report = {
        "experiment": "V7.5 vs V1 classifier-only prediction comparison",
        "benchmark_records": len(rows),
        "benchmark_identical": True,
        "threshold": 0.5,
        "training_performed": False,
        "checkpoints_modified": False,
        "overall": {
            "v7_5": metrics(rows, "v7_5_correct"),
            "v1_classifier_only": metrics(rows, "v1_correct"),
        },
        "prediction_agreement": sum(
            r["v7_5_prediction"] == r["v1_prediction"] for r in rows
        ),
        "prediction_changes": sum(
            r["v7_5_prediction"] != r["v1_prediction"] for r in rows
        ),
        "correctness_transition": {
            "both_correct": sum(r["v7_5_correct"] and r["v1_correct"] for r in rows),
            "v7_5_only_correct": sum(r["v7_5_correct"] and not r["v1_correct"] for r in rows),
            "v1_only_correct": sum(not r["v7_5_correct"] and r["v1_correct"] for r in rows),
            "both_wrong": sum(not r["v7_5_correct"] and not r["v1_correct"] for r in rows),
        },
        "by_category": grouped("category"),
        "by_factor": grouped("factor"),
        "records": rows,
    }

    with OUTPUT.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print("\nComparison report created:", OUTPUT)
    print("Benchmark records:", len(rows))
    print("V7.5:", report["overall"]["v7_5"])
    print("V1 classifier-only:", report["overall"]["v1_classifier_only"])
    print("Prediction changes:", report["prediction_changes"])
    print("Correctness transition:", report["correctness_transition"])
    print("Training performed: NO")
    print("Checkpoints modified: NO")


if __name__ == "__main__":
    main()

