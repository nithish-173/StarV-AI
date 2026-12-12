import sys
from pathlib import Path

# ============================================================
# Project Root / Import Path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import json

import torch

from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7
from learning.dataset.semantic_pair_tokenizer_v7 import (
    SemanticPairTokenizerV7,
)


# ============================================================
# Paths
# ============================================================

MODEL_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_3.pt"
)

VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_3_vocabulary.json"
)

BASE_VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_vocabulary_rebuilt.json"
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

            # ------------------------------------------------
            # Support benchmark pair field names
            # ------------------------------------------------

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

            # ------------------------------------------------
            # Label
            # ------------------------------------------------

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
# Padding Helper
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

    token_ids = encoded["token_ids"]
    segment_ids = encoded["segment_ids"]
    attention_mask = encoded["attention_mask"]

    token_ids = token_ids[
        :MAX_SEQUENCE_LENGTH
    ]

    segment_ids = segment_ids[
        :MAX_SEQUENCE_LENGTH
    ]

    attention_mask = attention_mask[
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
# Main
# ============================================================

def main():

    print("=" * 70)
    print("Semantic Pair Transformer V7.3")
    print("Protected Robustness Benchmark")
    print("=" * 70)

    print()
    print("Model:")
    print(
        "  ai_core/semantic_pair_transformer_v7_3.pt"
    )

    print()
    print("Benchmark:")
    print(
        "  learning/dataset/"
        "semantic_robustness_v7.jsonl"
    )

    print()
    print("IMPORTANT:")
    print("  This benchmark is evaluation-only.")
    print("  It is NOT used for training.")

    # ========================================================
    # Load Benchmark
    # ========================================================

    records = load_benchmark(
        BENCHMARK_FILE
    )

    total_records = len(records)

    expected_same = sum(
        1
        for record in records
        if record["label"] == 1
    )

    expected_different = sum(
        1
        for record in records
        if record["label"] == 0
    )

    print()
    print("-" * 70)
    print("Benchmark Dataset")
    print("-" * 70)

    print(
        f"Total pairs : {total_records}"
    )

    print(
        f"SAME        : {expected_same}"
    )

    print(
        f"DIFFERENT   : {expected_different}"
    )

    # ========================================================
    # Build Tokenizer
    # ========================================================

    print()
    print("-" * 70)
    print("Loading Tokenizer")
    print("-" * 70)

    tokenizer = (
        SemanticPairTokenizerV7
        .build_from_vocabulary_file(
            BASE_VOCABULARY_FILE
        )
    )

    print(
        f"Vocabulary size: "
        f"{len(tokenizer.token_to_id)}"
    )

    # ========================================================
    # Build Model
    # ========================================================

    print()
    print("-" * 70)
    print("Loading V7.3 Model")
    print("-" * 70)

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

    state_dict = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
    )

    model.load_state_dict(
        state_dict
    )

    model.to(DEVICE)
    model.eval()

    print(
        f"Parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    print(
        f"Device: {DEVICE}"
    )

    # ========================================================
    # Evaluation
    # ========================================================

    print()
    print("=" * 70)
    print("Evaluation")
    print("=" * 70)

    total_correct = 0

    same_total = 0
    same_correct = 0

    different_total = 0
    different_correct = 0

    failures = []

    results = []

    with torch.no_grad():

        for index, record in enumerate(
            records,
            start=1,
        ):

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

            correct = (
                predicted_label
                == actual_label
            )

            if correct:

                total_correct += 1

            if actual_label == 1:

                same_total += 1

                if correct:
                    same_correct += 1

            else:

                different_total += 1

                if correct:
                    different_correct += 1

            result = {
                "index": index,
                "id": record["id"],
                "text_a": record["text_a"],
                "text_b": record["text_b"],
                "actual": (
                    "SAME"
                    if actual_label == 1
                    else "DIFFERENT"
                ),
                "predicted": (
                    "SAME"
                    if predicted_label == 1
                    else "DIFFERENT"
                ),
                "probability_same": probability_same,
                "correct": correct,
            }

            results.append(result)

            if not correct:

                failures.append(result)

    # ========================================================
    # Metrics
    # ========================================================

    overall_accuracy = (
        total_correct
        / total_records
    ) * 100.0

    same_accuracy = (
        same_correct
        / same_total
    ) * 100.0

    different_accuracy = (
        different_correct
        / different_total
    ) * 100.0

    # ========================================================
    # Results
    # ========================================================

    print()
    print("-" * 70)
    print("V7.3 RESULTS")
    print("-" * 70)

    print(
        f"Total correct : "
        f"{total_correct}/{total_records}"
    )

    print(
        f"Overall       : "
        f"{overall_accuracy:.2f}%"
    )

    print(
        f"SAME          : "
        f"{same_correct}/{same_total} "
        f"({same_accuracy:.2f}%)"
    )

    print(
        f"DIFFERENT     : "
        f"{different_correct}/{different_total} "
        f"({different_accuracy:.2f}%)"
    )

    # ========================================================
    # Failures
    # ========================================================

    print()
    print("=" * 70)
    print("INCORRECT PREDICTIONS")
    print("=" * 70)

    if not failures:

        print()
        print("No incorrect predictions.")

    else:

        for failure in failures:

            print()
            print(
                f"[{failure['index']:02d}] "
                f"{failure['actual']} predicted as "
                f"{failure['predicted']}"
            )

            print(
                f"  A: {failure['text_a']}"
            )

            print(
                f"  B: {failure['text_b']}"
            )

            print(
                f"  P(SAME): "
                f"{failure['probability_same']:.4f}"
            )

    # ========================================================
    # Full Pair Results
    # ========================================================

    print()
    print("=" * 70)
    print("ALL PAIR RESULTS")
    print("=" * 70)

    for result in results:

        status = (
            "PASS"
            if result["correct"]
            else "FAIL"
        )

        print(
            f"{result['index']:02d}. "
            f"{status:<4} | "
            f"Actual: {result['actual']:<10} | "
            f"Predicted: {result['predicted']:<10} | "
            f"P(SAME): "
            f"{result['probability_same']:.4f}"
        )

    # ========================================================
    # Final Summary
    # ========================================================

    print()
    print("=" * 70)
    print("V7.3 BENCHMARK COMPLETE")
    print("=" * 70)

    print(
        f"Overall accuracy : "
        f"{overall_accuracy:.2f}%"
    )

    print(
        f"SAME accuracy    : "
        f"{same_accuracy:.2f}%"
    )

    print(
        f"DIFFERENT accuracy: "
        f"{different_accuracy:.2f}%"
    )

    print(
        f"Failures         : "
        f"{len(failures)}"
    )

    print()
    print(
        "Protected benchmark remained "
        "evaluation-only."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()