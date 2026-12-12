import sys
from pathlib import Path

# ============================================================
# Project Root / Import Path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Imports
# ============================================================

import json

import torch

from ai_core.semantic_pair_transformer_v7 import (
    SemanticPairTransformerV7,
)

from learning.dataset.semantic_pair_tokenizer_v7 import (
    SemanticPairTokenizerV7,
)


# ============================================================
# Paths
# ============================================================

BASE_VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_vocabulary_rebuilt.json"
)

V7_MODEL_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7.pt"
)

V7_2_MODEL_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_2.pt"
)

V7_3_MODEL_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_3.pt"
)

BENCHMARK_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)


# ============================================================
# Configuration
# ============================================================

MAX_SEQUENCE_LENGTH = 256

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
DROPOUT = 0.1

DEVICE = torch.device("cpu")


# ============================================================
# Category Mapping
# ============================================================

CATEGORY_KEYWORDS = {
    "CPU/Processor": [
        "cpu",
        "processor",
        "instruction execution",
        "performs calculations",
        "carries out computations",
        "program operations",
        "program tasks",
    ],

    "Display/Monitor": [
        "monitor",
        "display",
        "screen",
        "visual output",
        "visual information",
        "graphical information",
        "graphics",
    ],

    "RAM/Memory": [
        "ram",
        "memory",
        "temporary storage",
        "working storage",
        "active tasks",
        "temporary data",
        "working data",
    ],

    "Keyboard/Input": [
        "keyboard",
        "user input",
        "text input",
        "enter information",
        "input device",
        "sends input",
    ],

    "SSD/Storage": [
        "ssd",
        "solid-state",
        "storage",
        "persistent",
        "permanent storage",
        "retains files",
        "keeps files",
        "stored",
    ],

    "OS/System Software": [
        "os",
        "system software",
        "hardware resources",
        "computer hardware",
        "manages hardware",
    ],
}


# ============================================================
# Load Benchmark
# ============================================================

def load_benchmark(path):

    records = []

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:

                raise ValueError(
                    f"Invalid JSON in {path} at line "
                    f"{line_number}: {exc}"
                )

            if (
                "text_a" in record
                and "text_b" in record
            ):

                text_a = record["text_a"]
                text_b = record["text_b"]

            elif (
                "sentence_a" in record
                and "sentence_b" in record
            ):

                text_a = record["sentence_a"]
                text_b = record["sentence_b"]

            else:

                raise ValueError(
                    f"Missing pair fields in {path} "
                    f"at line {line_number}"
                )

            if "label" not in record:

                raise ValueError(
                    f"Missing label in {path} "
                    f"at line {line_number}"
                )

            raw_label = record["label"]

            if isinstance(raw_label, str):

                label_name = (
                    raw_label.strip().upper()
                )

                if label_name == "SAME":
                    label = 1

                elif label_name == "DIFFERENT":
                    label = 0

                else:

                    raise ValueError(
                        f"Unknown label '{raw_label}' "
                        f"in {path} at line "
                        f"{line_number}"
                    )

            else:

                label = int(raw_label)

                if label not in (0, 1):

                    raise ValueError(
                        f"Label must be 0 or 1 in "
                        f"{path} at line "
                        f"{line_number}"
                    )

            records.append(
                {
                    "id": record.get(
                        "id",
                        f"pair_{len(records) + 1:02d}",
                    ),
                    "text_a": str(text_a),
                    "text_b": str(text_b),
                    "label": label,
                }
            )

    return records


# ============================================================
# Category Detection
# ============================================================

def detect_category(text_a, text_b):

    combined_text = (
        f"{text_a} {text_b}"
    ).lower()

    matches = {}

    for category, keywords in CATEGORY_KEYWORDS.items():

        score = 0

        for keyword in keywords:

            if keyword.lower() in combined_text:
                score += 1

        if score > 0:
            matches[category] = score

    if not matches:
        return "Unknown"

    return max(
        matches,
        key=matches.get,
    )


# ============================================================
# Prepare Pair
# ============================================================

def prepare_pair(
    tokenizer,
    text_a,
    text_b,
):

    encoded = tokenizer.encode_pair(
        text_a,
        text_b,
        max_length=MAX_SEQUENCE_LENGTH,
    )

    token_ids = encoded["token_ids"][
        :MAX_SEQUENCE_LENGTH
    ]

    segment_ids = encoded["segment_ids"][
        :MAX_SEQUENCE_LENGTH
    ]

    attention_mask = encoded["attention_mask"][
        :MAX_SEQUENCE_LENGTH
    ]

    return (
        torch.tensor(
            [token_ids],
            dtype=torch.long,
            device=DEVICE,
        ),
        torch.tensor(
            [segment_ids],
            dtype=torch.long,
            device=DEVICE,
        ),
        torch.tensor(
            [attention_mask],
            dtype=torch.long,
            device=DEVICE,
        ),
    )


# ============================================================
# Load Model
# ============================================================

def load_model(
    model_file,
    tokenizer,
):

    model = SemanticPairTransformerV7(
        vocab_size=len(
            tokenizer.token_to_id
        ),
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
        num_segments=2,
    )

    checkpoint = torch.load(
        model_file,
        map_location=DEVICE,
    )

    # --------------------------------------------------------
    # Compatibility with different checkpoint formats
    #
    # Older V7/V7.2 checkpoints:
    # {
    #     "model_state_dict": ...,
    #     "vocab_size": ...,
    #     ...
    # }
    #
    # V7.3 checkpoint:
    # {
    #     "token_embedding.weight": ...,
    #     ...
    # }
    # --------------------------------------------------------

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        state_dict = checkpoint[
            "model_state_dict"
        ]

    else:

        state_dict = checkpoint

    model.load_state_dict(
        state_dict
    )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# Evaluate One Model
# ============================================================

def evaluate_model(
    model,
    tokenizer,
    records,
):

    results = []

    with torch.no_grad():

        for record in records:

            token_ids, segment_ids, attention_mask = (
                prepare_pair(
                    tokenizer,
                    record["text_a"],
                    record["text_b"],
                )
            )

            logits = model(
                token_ids,
                segment_ids,
                attention_mask,
            )

            logit = logits.item()

            probability_same = torch.sigmoid(
                torch.tensor(logit)
            ).item()

            predicted_label = (
                1
                if logit > 0
                else 0
            )

            actual_label = record["label"]

            results.append(
                {
                    "id": record["id"],
                    "text_a": record["text_a"],
                    "text_b": record["text_b"],
                    "actual": actual_label,
                    "predicted": predicted_label,
                    "probability_same": probability_same,
                    "correct": (
                        predicted_label
                        == actual_label
                    ),
                    "category": detect_category(
                        record["text_a"],
                        record["text_b"],
                    ),
                }
            )

    return results


# ============================================================
# Accuracy Helper
# ============================================================

def calculate_accuracy(
    results,
    label=None,
):

    filtered = results

    if label is not None:

        filtered = [
            result
            for result in results
            if result["actual"] == label
        ]

    if not filtered:
        return 0.0

    correct = sum(
        1
        for result in filtered
        if result["correct"]
    )

    return (
        correct
        / len(filtered)
    ) * 100.0


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("V7.3 Failure Analysis")
    print("V7.2 vs V7.3 Protected Benchmark")
    print("=" * 70)

    print()

    print("Benchmark:")
    print(
        "  learning/dataset/"
        "semantic_robustness_v7.jsonl"
    )

    print()

    print("Evaluation only.")
    print("No training is performed.")
    print("No benchmark data is modified.")

    # ========================================================
    # Load Benchmark
    # ========================================================

    records = load_benchmark(
        BENCHMARK_FILE
    )

    print()

    print("-" * 70)
    print("Benchmark")
    print("-" * 70)

    print(
        f"Total pairs : {len(records)}"
    )

    print(
        f"SAME        : "
        f"{sum(r['label'] == 1 for r in records)}"
    )

    print(
        f"DIFFERENT   : "
        f"{sum(r['label'] == 0 for r in records)}"
    )

    # ========================================================
    # Tokenizer
    # ========================================================

    tokenizer = (
        SemanticPairTokenizerV7
        .build_from_vocabulary_file(
            BASE_VOCABULARY_FILE
        )
    )

    print()

    print(
        f"Vocabulary size: "
        f"{len(tokenizer.token_to_id)}"
    )

    # ========================================================
    # Load Models
    # ========================================================

    print()

    print("-" * 70)
    print("Loading Models")
    print("-" * 70)

    model_v7 = load_model(
        V7_MODEL_FILE,
        tokenizer,
    )

    model_v7_2 = load_model(
        V7_2_MODEL_FILE,
        tokenizer,
    )

    model_v7_3 = load_model(
        V7_3_MODEL_FILE,
        tokenizer,
    )

    print("V7.0  loaded")
    print("V7.2  loaded")
    print("V7.3  loaded")

    # ========================================================
    # Evaluate
    # ========================================================

    results_v7 = evaluate_model(
        model_v7,
        tokenizer,
        records,
    )

    results_v7_2 = evaluate_model(
        model_v7_2,
        tokenizer,
        records,
    )

    results_v7_3 = evaluate_model(
        model_v7_3,
        tokenizer,
        records,
    )

    # ========================================================
    # Overall Comparison
    # ========================================================

    print()

    print("=" * 70)
    print("OVERALL COMPARISON")
    print("=" * 70)

    print()

    print(
        f"{'Version':<10}"
        f"{'Overall':>12}"
        f"{'SAME':>12}"
        f"{'DIFFERENT':>14}"
    )

    print("-" * 48)

    for name, results in [
        ("V7.0", results_v7),
        ("V7.2", results_v7_2),
        ("V7.3", results_v7_3),
    ]:

        overall = calculate_accuracy(
            results
        )

        same = calculate_accuracy(
            results,
            label=1,
        )

        different = calculate_accuracy(
            results,
            label=0,
        )

        print(
            f"{name:<10}"
            f"{overall:>11.2f}%"
            f"{same:>11.2f}%"
            f"{different:>13.2f}%"
        )

    # ========================================================
    # Pair-by-Pair Comparison
    # ========================================================

    print()

    print("=" * 70)
    print("PAIR-BY-PAIR V7.2 → V7.3 COMPARISON")
    print("=" * 70)

    categories = {}

    for index, (
        v7_2,
        v7_3,
    ) in enumerate(
        zip(
            results_v7_2,
            results_v7_3,
        ),
        start=1,
    ):

        category = v7_3["category"]

        categories.setdefault(
            category,
            {
                "total": 0,
                "same_total": 0,
                "v7_2_correct": 0,
                "v7_3_correct": 0,
                "improved": 0,
                "regressed": 0,
            },
        )

        category_data = categories[
            category
        ]

        category_data["total"] += 1

        if v7_3["actual"] == 1:
            category_data["same_total"] += 1

        if v7_2["correct"]:

            category_data[
                "v7_2_correct"
            ] += 1

        if v7_3["correct"]:

            category_data[
                "v7_3_correct"
            ] += 1

        if (
            not v7_2["correct"]
            and v7_3["correct"]
        ):

            category_data["improved"] += 1

        elif (
            v7_2["correct"]
            and not v7_3["correct"]
        ):

            category_data["regressed"] += 1

        status = ""

        if (
            not v7_2["correct"]
            and v7_3["correct"]
        ):

            status = "IMPROVED"

        elif (
            v7_2["correct"]
            and not v7_3["correct"]
        ):

            status = "REGRESSED"

        elif (
            v7_2["correct"]
            and v7_3["correct"]
        ):

            status = "STABLE PASS"

        else:

            status = "STABLE FAIL"

        actual_name = (
            "SAME"
            if v7_3["actual"] == 1
            else "DIFFERENT"
        )

        print()

        print(
            f"[{index:02d}] "
            f"{status}"
        )

        print(
            f"  Category : "
            f"{category}"
        )

        print(
            f"  Actual   : "
            f"{actual_name}"
        )

        print(
            f"  A        : "
            f"{v7_3['text_a']}"
        )

        print(
            f"  B        : "
            f"{v7_3['text_b']}"
        )

        print(
            f"  V7.2     : "
            f"{'PASS' if v7_2['correct'] else 'FAIL'} "
            f"| P(SAME)="
            f"{v7_2['probability_same']:.4f}"
        )

        print(
            f"  V7.3     : "
            f"{'PASS' if v7_3['correct'] else 'FAIL'} "
            f"| P(SAME)="
            f"{v7_3['probability_same']:.4f}"
        )

        probability_change = (
            v7_3["probability_same"]
            - v7_2["probability_same"]
        )

        print(
            f"  ΔP(SAME) : "
            f"{probability_change:+.4f}"
        )

    # ========================================================
    # Transition Summary
    # ========================================================

    both_pass = 0
    both_fail = 0
    v7_2_pass_v7_3_fail = 0
    v7_2_fail_v7_3_pass = 0

    same_both_pass = 0
    same_both_fail = 0
    same_regressed = 0
    same_improved = 0

    different_both_pass = 0
    different_both_fail = 0
    different_regressed = 0
    different_improved = 0

    for v7_2, v7_3 in zip(
        results_v7_2,
        results_v7_3,
    ):

        if (
            v7_2["correct"]
            and v7_3["correct"]
        ):

            both_pass += 1

        elif (
            not v7_2["correct"]
            and not v7_3["correct"]
        ):

            both_fail += 1

        elif (
            v7_2["correct"]
            and not v7_3["correct"]
        ):

            v7_2_pass_v7_3_fail += 1

        elif (
            not v7_2["correct"]
            and v7_3["correct"]
        ):

            v7_2_fail_v7_3_pass += 1

        if v7_3["actual"] == 1:

            if (
                v7_2["correct"]
                and v7_3["correct"]
            ):

                same_both_pass += 1

            elif (
                not v7_2["correct"]
                and not v7_3["correct"]
            ):

                same_both_fail += 1

            elif (
                v7_2["correct"]
                and not v7_3["correct"]
            ):

                same_regressed += 1

            elif (
                not v7_2["correct"]
                and v7_3["correct"]
            ):

                same_improved += 1

        else:

            if (
                v7_2["correct"]
                and v7_3["correct"]
            ):

                different_both_pass += 1

            elif (
                not v7_2["correct"]
                and not v7_3["correct"]
            ):

                different_both_fail += 1

            elif (
                v7_2["correct"]
                and not v7_3["correct"]
            ):

                different_regressed += 1

            elif (
                not v7_2["correct"]
                and v7_3["correct"]
            ):

                different_improved += 1

    print()

    print("=" * 70)
    print("TRANSITION SUMMARY")
    print("=" * 70)

    print()

    print(
        f"Both PASS             : "
        f"{both_pass}"
    )

    print(
        f"Both FAIL             : "
        f"{both_fail}"
    )

    print(
        f"V7.2 PASS → V7.3 FAIL : "
        f"{v7_2_pass_v7_3_fail}"
    )

    print(
        f"V7.2 FAIL → V7.3 PASS : "
        f"{v7_2_fail_v7_3_pass}"
    )

    print()

    print("SAME PAIRS")
    print("-" * 40)

    print(
        f"Both PASS             : "
        f"{same_both_pass}"
    )

    print(
        f"Both FAIL             : "
        f"{same_both_fail}"
    )

    print(
        f"V7.2 PASS → V7.3 FAIL : "
        f"{same_regressed}"
    )

    print(
        f"V7.2 FAIL → V7.3 PASS : "
        f"{same_improved}"
    )

    print()

    print("DIFFERENT PAIRS")
    print("-" * 40)

    print(
        f"Both PASS             : "
        f"{different_both_pass}"
    )

    print(
        f"Both FAIL             : "
        f"{different_both_fail}"
    )

    print(
        f"V7.2 PASS → V7.3 FAIL : "
        f"{different_regressed}"
    )

    print(
        f"V7.2 FAIL → V7.3 PASS : "
        f"{different_improved}"
    )

    # ========================================================
    # Category Summary
    # ========================================================

    print()

    print("=" * 70)
    print("CATEGORY SUMMARY")
    print("=" * 70)

    print()

    print(
        f"{'Category':<22}"
        f"{'Total':>7}"
        f"{'V7.2':>9}"
        f"{'V7.3':>9}"
        f"{'Improved':>11}"
        f"{'Regressed':>11}"
    )

    print("-" * 72)

    for category, data in sorted(
        categories.items()
    ):

        v7_2_accuracy = (
            data["v7_2_correct"]
            / data["total"]
        ) * 100.0

        v7_3_accuracy = (
            data["v7_3_correct"]
            / data["total"]
        ) * 100.0

        print(
            f"{category:<22}"
            f"{data['total']:>7}"
            f"{v7_2_accuracy:>8.2f}%"
            f"{v7_3_accuracy:>8.2f}%"
            f"{data['improved']:>10}"
            f"{data['regressed']:>10}"
        )

    # ========================================================
    # SAME-Only Probability Changes
    # ========================================================

    same_probability_changes = []

    for v7_2, v7_3 in zip(
        results_v7_2,
        results_v7_3,
    ):

        if v7_3["actual"] == 1:

            change = (
                v7_3["probability_same"]
                - v7_2["probability_same"]
            )

            same_probability_changes.append(
                {
                    "id": v7_3["id"],
                    "change": change,
                    "v7_2": (
                        v7_2[
                            "probability_same"
                        ]
                    ),
                    "v7_3": (
                        v7_3[
                            "probability_same"
                        ]
                    ),
                    "text_a": v7_3["text_a"],
                    "text_b": v7_3["text_b"],
                }
            )

    same_probability_changes.sort(
        key=lambda item: item["change"]
    )

    print()

    print("=" * 70)
    print("LARGEST SAME-PROBABILITY CHANGES")
    print("=" * 70)

    print()

    print("Largest decreases:")

    for item in same_probability_changes[:5]:

        print(
            f"  {item['id']} "
            f"{item['v7_2']:.4f} → "
            f"{item['v7_3']:.4f} "
            f"({item['change']:+.4f})"
        )

    print()

    print("Largest increases:")

    for item in reversed(
        same_probability_changes[-5:]
    ):

        print(
            f"  {item['id']} "
            f"{item['v7_2']:.4f} → "
            f"{item['v7_3']:.4f} "
            f"({item['change']:+.4f})"
        )

    # ========================================================
    # Final
    # ========================================================

    print()

    print("=" * 70)
    print("V7.3 FAILURE ANALYSIS COMPLETE")
    print("=" * 70)

    print()

    print(
        "No training was performed."
    )

    print(
        "The protected benchmark was "
        "read-only."
    )

    print(
        "All V7/V7.2/V7.3 checkpoints "
        "remain untouched."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()