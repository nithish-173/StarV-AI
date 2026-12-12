
import importlib.util
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = ROOT / "learning" / "evaluation"

COMPARISON_PATH = (
    EVALUATION_DIR
    / "semantic_repeated_sentence_model_comparison.py"
)


def load_comparison_module():
    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(
            f"Comparison script not found: {COMPARISON_PATH}"
        )

    spec = importlib.util.spec_from_file_location(
        "semantic_repeated_sentence_model_comparison",
        COMPARISON_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not import comparison script."
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def main():
    print("=" * 76)
    print("V7.5 VS V7.7 — ERROR BREAKDOWN")
    print("=" * 76)
    print(
        "Read-only evaluation on existing mixed-context training pairs."
    )
    print(
        "This is not an unseen-data generalization benchmark."
    )
    print(
        "No training, checkpoint saving, or dataset modification.\n"
    )

    comparison = load_comparison_module()
    evaluator = comparison.load_existing_evaluator()
    records = comparison.load_training_pairs()
    mixed = comparison.find_mixed_label_contexts(records)

    # Build unique source records from mixed-label contexts.
    unique_pairs = {}

    for occurrences in mixed.values():
        for item in occurrences:
            key = (
                comparison.normalize_text(item["a"]),
                comparison.normalize_text(item["b"]),
                item["label"],
                item["file"],
                item["line"],
            )
            unique_pairs[key] = item

    print("Training pairs loaded:", len(records))
    print("Mixed-label repeated sentences:", len(mixed))
    print(
        "Unique mixed-context records:",
        len(unique_pairs),
    )

    # Load existing checkpoints; do not train or save anything.
    models = {}

    for name, paths in comparison.MODELS.items():
        print(f"\nLoading {name}...")

        models[name] = comparison.load_model_and_tokenizer(
            evaluator,
            paths["checkpoint"],
            paths["vocabulary"],
        )

        print(f"{name} loaded.")

    # Evaluate every selected source pair with both models.
    rows = []

    for item in unique_pairs.values():
        predictions = {}

        for name, (model, tokenizer) in models.items():
            prediction, probability = (
                comparison.predict_probability(
                    model,
                    tokenizer,
                    item["a"],
                    item["b"],
                )
            )

            predictions[name] = {
                "prediction": prediction,
                "p_same": probability,
                "correct": prediction == item["label"],
            }

        rows.append({
            **item,
            "v75": predictions["V7.5"],
            "v77": predictions["V7.7"],
        })

    # ---------------------------------------------------------
    # 1. LABEL-WISE ACCURACY
    # ---------------------------------------------------------

    print("\n" + "=" * 76)
    print("1. LABEL-WISE ACCURACY")
    print("=" * 76)

    for label in ("SAME", "DIFFERENT"):
        subset = [
            row for row in rows
            if row["label"] == label
        ]

        print(f"\nExpected {label}: {len(subset)} pairs")

        for name, key in (
            ("V7.5", "v75"),
            ("V7.7", "v77"),
        ):
            correct = sum(
                row[key]["correct"]
                for row in subset
            )

            total = len(subset)
            accuracy = 100 * correct / max(total, 1)

            print(
                f"  {name}: {correct}/{total} "
                f"({accuracy:.2f}%)"
            )

    # ---------------------------------------------------------
    # 2. OUTCOME TRANSITIONS
    # ---------------------------------------------------------

    print("\n" + "=" * 76)
    print("2. OUTCOME TRANSITIONS")
    print("=" * 76)

    buckets = {
        "BOTH_CORRECT": [],
        "V7_5_ONLY_CORRECT": [],
        "V7_7_ONLY_CORRECT": [],
        "BOTH_WRONG": [],
    }

    for row in rows:
        old_correct = row["v75"]["correct"]
        new_correct = row["v77"]["correct"]

        if old_correct and new_correct:
            buckets["BOTH_CORRECT"].append(row)

        elif old_correct and not new_correct:
            buckets["V7_5_ONLY_CORRECT"].append(row)

        elif not old_correct and new_correct:
            buckets["V7_7_ONLY_CORRECT"].append(row)

        else:
            buckets["BOTH_WRONG"].append(row)

    for name, subset in buckets.items():
        print(f"{name}: {len(subset)}")

    net_change = (
        len(buckets["V7_7_ONLY_CORRECT"])
        - len(buckets["V7_5_ONLY_CORRECT"])
    )

    print(
        "\nV7.7 net correct-pair change vs V7.5: "
        f"{net_change:+d}"
    )

    # ---------------------------------------------------------
    # 3. PREDICTION TRANSITIONS
    # ---------------------------------------------------------

    print("\n" + "=" * 76)
    print("3. PREDICTION TRANSITIONS")
    print("=" * 76)

    transitions = Counter()

    for row in rows:
        transitions[
            (
                row["label"],
                row["v75"]["prediction"],
                row["v77"]["prediction"],
            )
        ] += 1

    for label in ("SAME", "DIFFERENT"):
        print(f"\nExpected {label}:")

        found = False

        for (
            expected,
            old_prediction,
            new_prediction,
        ), count in sorted(transitions.items()):

            if expected == label:
                found = True

                print(
                    f"  V7.5 {old_prediction} -> "
                    f"V7.7 {new_prediction}: {count}"
                )

        if not found:
            print("  No records.")

    # ---------------------------------------------------------
    # 4. V7.7 REGRESSIONS
    # ---------------------------------------------------------

    print("\n" + "=" * 76)
    print("4. V7.7 REGRESSIONS")
    print("=" * 76)

    regressions = buckets["V7_5_ONLY_CORRECT"]

    print("Count:", len(regressions))

    for row in regressions:
        print(
            f"\n{row['file']}:{row['line']} "
            f"expected={row['label']}"
        )

        print(f"  A: {row['a']}")
        print(f"  B: {row['b']}")

        print(
            f"  V7.5={row['v75']['prediction']} "
            f"P(SAME)={row['v75']['p_same']:.4f}"
        )

        print(
            f"  V7.7={row['v77']['prediction']} "
            f"P(SAME)={row['v77']['p_same']:.4f}"
        )

    # ---------------------------------------------------------
    # 5. V7.7 IMPROVEMENTS
    # ---------------------------------------------------------

    print("\n" + "=" * 76)
    print("5. V7.7 IMPROVEMENTS")
    print("=" * 76)

    improvements = buckets["V7_7_ONLY_CORRECT"]

    print("Count:", len(improvements))

    for row in improvements:
        print(
            f"\n{row['file']}:{row['line']} "
            f"expected={row['label']}"
        )

        print(f"  A: {row['a']}")
        print(f"  B: {row['b']}")

        print(
            f"  V7.5={row['v75']['prediction']} "
            f"P(SAME)={row['v75']['p_same']:.4f}"
        )

        print(
            f"  V7.7={row['v77']['prediction']} "
            f"P(SAME)={row['v77']['p_same']:.4f}"
        )

    # ---------------------------------------------------------
    # COMPLETE
    # ---------------------------------------------------------

    print("\n" + "=" * 76)
    print("DIAGNOSTIC COMPLETE")
    print(
        "Use these results to choose a targeted next experiment."
    )
    print(
        "Training-pair accuracy does not establish generalization."
    )
    print("No files were modified by this diagnostic.")
    print("=" * 76)


if __name__ == "__main__":
    main()
