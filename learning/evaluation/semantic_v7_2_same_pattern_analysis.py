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

V7_2_MODEL_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_2.pt"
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
        "instruction",
        "instructions",
        "calculations",
        "computations",
        "operations",
        "tasks",
        "executes",
        "executes instructions",
        "performs calculations",
        "carries out computations",
        "program operations",
        "program tasks",
    ],

    "Display/Monitor": [
        "monitor",
        "display",
        "screen",
        "images",
        "visual output",
        "visual information",
        "graphical information",
        "graphics",
        "shows",
        "presents",
    ],

    "RAM/Memory": [
        "ram",
        "memory",
        "temporary",
        "working storage",
        "working data",
        "active tasks",
        "active applications",
        "running programs",
        "execution",
        "stores data",
        "holds data",
    ],

    "Keyboard/Input": [
        "keyboard",
        "user input",
        "text input",
        "enter information",
        "enter text",
        "input device",
        "sends input",
        "type information",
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
        "stores files",
        "shutdown",
    ],

    "OS/System Software": [
        "os",
        "operating system",
        "system software",
        "hardware resources",
        "computer hardware",
        "system resources",
        "manages hardware",
        "manages resources",
        "controls hardware",
        "system-level control",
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

            record = json.loads(line)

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
                    f"Missing pair fields at line "
                    f"{line_number}"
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
                        f"Unknown label at line "
                        f"{line_number}"
                    )

            else:

                label = int(raw_label)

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

    combined = (
        f"{text_a} {text_b}"
    ).lower()

    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():

        score = 0

        for keyword in keywords:

            if keyword.lower() in combined:
                score += 1

        if score > 0:
            scores[category] = score

    if not scores:
        return "Unknown"

    return max(
        scores,
        key=scores.get,
    )


# ============================================================
# Load Model
# ============================================================

def load_model():

    tokenizer = (
        SemanticPairTokenizerV7
        .build_from_vocabulary_file(
            BASE_VOCABULARY_FILE
        )
    )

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
        V7_2_MODEL_FILE,
        map_location=DEVICE,
    )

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

    return tokenizer, model


# ============================================================
# Evaluate Pair
# ============================================================

def evaluate_pair(
    tokenizer,
    model,
    text_a,
    text_b,
):

    encoded = tokenizer.encode_pair(
        text_a,
        text_b,
        max_length=MAX_SEQUENCE_LENGTH,
    )

    token_ids = torch.tensor(
        [encoded["token_ids"][
            :MAX_SEQUENCE_LENGTH
        ]],
        dtype=torch.long,
        device=DEVICE,
    )

    segment_ids = torch.tensor(
        [encoded["segment_ids"][
            :MAX_SEQUENCE_LENGTH
        ]],
        dtype=torch.long,
        device=DEVICE,
    )

    attention_mask = torch.tensor(
        [encoded["attention_mask"][
            :MAX_SEQUENCE_LENGTH
        ]],
        dtype=torch.long,
        device=DEVICE,
    )

    with torch.no_grad():

        logits = model(
            token_ids,
            segment_ids,
            attention_mask,
        )

        probability_same = torch.sigmoid(
            logits
        ).item()

    predicted = (
        1
        if probability_same >= 0.5
        else 0
    )

    return predicted, probability_same


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("V7.2 SAME-PATTERN ANALYSIS")
    print("=" * 70)

    print()
    print("Evaluation only.")
    print("No training.")
    print("Protected benchmark remains read-only.")

    # ========================================================
    # Load
    # ========================================================

    records = load_benchmark(
        BENCHMARK_FILE
    )

    tokenizer, model = load_model()

    print()
    print(
        f"Benchmark pairs : {len(records)}"
    )

    print(
        f"Vocabulary      : "
        f"{len(tokenizer.token_to_id)}"
    )

    # ========================================================
    # Analyze
    # ========================================================

    same_records = [
        record
        for record in records
        if record["label"] == 1
    ]

    categories = {}

    results = []

    for record in same_records:

        predicted, probability = evaluate_pair(
            tokenizer,
            model,
            record["text_a"],
            record["text_b"],
        )

        correct = predicted == 1

        category = detect_category(
            record["text_a"],
            record["text_b"],
        )

        categories.setdefault(
            category,
            {
                "total": 0,
                "pass": 0,
                "fail": 0,
            },
        )

        categories[category]["total"] += 1

        if correct:
            categories[category]["pass"] += 1
        else:
            categories[category]["fail"] += 1

        results.append(
            {
                "id": record["id"],
                "category": category,
                "text_a": record["text_a"],
                "text_b": record["text_b"],
                "probability": probability,
                "correct": correct,
            }
        )

    # ========================================================
    # Overall
    # ========================================================

    total = len(results)

    passed = sum(
        1
        for result in results
        if result["correct"]
    )

    failed = total - passed

    print()
    print("=" * 70)
    print("SAME-PAIR OVERVIEW")
    print("=" * 70)

    print()
    print(f"Total SAME pairs : {total}")
    print(f"PASS             : {passed}")
    print(f"FAIL             : {failed}")

    if total:
        print(
            f"SAME accuracy    : "
            f"{passed / total * 100:.2f}%"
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
        f"{'Total':>8}"
        f"{'PASS':>8}"
        f"{'FAIL':>8}"
        f"{'Accuracy':>12}"
    )

    print("-" * 60)

    for category, data in sorted(
        categories.items()
    ):

        accuracy = (
            data["pass"]
            / data["total"]
            * 100
        )

        print(
            f"{category:<22}"
            f"{data['total']:>8}"
            f"{data['pass']:>8}"
            f"{data['fail']:>8}"
            f"{accuracy:>11.2f}%"
        )

    # ========================================================
    # Successful SAME Patterns
    # ========================================================

    print()
    print("=" * 70)
    print("SUCCESSFUL SAME PAIRS")
    print("=" * 70)

    successful = [
        result
        for result in results
        if result["correct"]
    ]

    for result in successful:

        print()
        print(
            f"[{result['id']}] "
            f"{result['category']}"
        )

        print(
            f"  P(SAME) : "
            f"{result['probability']:.4f}"
        )

        print(
            f"  A       : "
            f"{result['text_a']}"
        )

        print(
            f"  B       : "
            f"{result['text_b']}"
        )

    # ========================================================
    # Failed SAME Patterns
    # ========================================================

    print()
    print("=" * 70)
    print("FAILED SAME PAIRS")
    print("=" * 70)

    failed_results = [
        result
        for result in results
        if not result["correct"]
    ]

    for result in failed_results:

        print()
        print(
            f"[{result['id']}] "
            f"{result['category']}"
        )

        print(
            f"  P(SAME) : "
            f"{result['probability']:.4f}"
        )

        print(
            f"  A       : "
            f"{result['text_a']}"
        )

        print(
            f"  B       : "
            f"{result['text_b']}"
        )

    # ========================================================
    # Confidence Comparison
    # ========================================================

    print()
    print("=" * 70)
    print("CONFIDENCE COMPARISON")
    print("=" * 70)

    if successful:

        average_success_probability = (
            sum(
                result["probability"]
                for result in successful
            )
            / len(successful)
        )

        print(
            f"Average PASS P(SAME) : "
            f"{average_success_probability:.4f}"
        )

    if failed_results:

        average_failure_probability = (
            sum(
                result["probability"]
                for result in failed_results
            )
            / len(failed_results)
        )

        print(
            f"Average FAIL P(SAME) : "
            f"{average_failure_probability:.4f}"
        )

    # ========================================================
    # Final
    # ========================================================

    print()
    print("=" * 70)
    print("V7.2 SAME-PATTERN ANALYSIS COMPLETE")
    print("=" * 70)

    print()
    print("No training was performed.")
    print("No benchmark data was modified.")
    print("V7.2 checkpoint remains untouched.")

    print("=" * 70)


if __name__ == "__main__":
    main()