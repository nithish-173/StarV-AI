import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.semantic_pair_transformer_v7 import (
    SemanticPairTransformerV7,
)


# =========================================================
# Paths
# =========================================================

CHECKPOINT_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_5.pt"
)

VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_5_vocabulary.json"
)

BENCHMARK_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)


# =========================================================
# Configuration
# =========================================================

DEVICE = torch.device("cpu")

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 256
DROPOUT = 0.1


# =========================================================
# Tokenizer
# =========================================================

class V75Tokenizer:

    def __init__(self, vocabulary_file):

        with open(
            vocabulary_file,
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

        self.token_to_id = data["token_to_id"]

        self.pad_id = self.token_to_id["<PAD>"]
        self.unk_id = self.token_to_id["<UNK>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]
        self.sep_id = self.token_to_id["<SEP>"]

        self.vocab_size = len(
            self.token_to_id
        )

    def tokenize(self, text):

        return text.lower().strip().split()

    def encode_pair(
        self,
        text_a,
        text_b,
    ):

        tokens_a = self.tokenize(text_a)
        tokens_b = self.tokenize(text_b)

        tokens = (
            ["<BOS>"]
            + tokens_a
            + ["<SEP>"]
            + tokens_b
            + ["<EOS>"]
        )

        segment_ids = (
            [0]
            + [0] * len(tokens_a)
            + [0]
            + [1] * len(tokens_b)
            + [1]
        )

        token_ids = [
            self.token_to_id.get(
                token,
                self.unk_id,
            )
            for token in tokens
        ]

        token_ids = token_ids[
            :MAX_SEQUENCE_LENGTH
        ]

        segment_ids = segment_ids[
            :MAX_SEQUENCE_LENGTH
        ]

        attention_mask = [
            1
        ] * len(token_ids)

        padding_length = (
            MAX_SEQUENCE_LENGTH
            - len(token_ids)
        )

        if padding_length > 0:

            token_ids += [
                self.pad_id
            ] * padding_length

            segment_ids += [
                0
            ] * padding_length

            attention_mask += [
                0
            ] * padding_length

        return {
            "token_ids": torch.tensor(
                [token_ids],
                dtype=torch.long,
            ),
            "segment_ids": torch.tensor(
                [segment_ids],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                [attention_mask],
                dtype=torch.long,
            ),
        }


# =========================================================
# Load benchmark
# =========================================================

def load_benchmark():

    records = []

    with open(
        BENCHMARK_FILE,
        "r",
        encoding="utf-8",
    ) as f:

        for line_number, line in enumerate(
            f,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            record = json.loads(line)

            if (
                "text_a" not in record
                or "text_b" not in record
                or "label" not in record
            ):
                raise ValueError(
                    f"Invalid benchmark record "
                    f"at line {line_number}"
                )

            records.append(record)

    return records


# =========================================================
# Label helper
# =========================================================

def label_name(label):

    return (
        "SAME"
        if int(label) == 1
        else "DIFFERENT"
    )


# =========================================================
# Main
# =========================================================

def main():

    print("=" * 72)
    print(
        "Semantic Robustness Benchmark - V7.5"
    )
    print("=" * 72)

    print(
        "\nCheckpoint:"
    )
    print(CHECKPOINT_FILE)

    print(
        "\nVocabulary:"
    )
    print(VOCABULARY_FILE)

    print(
        "\nProtected benchmark:"
    )
    print(BENCHMARK_FILE)

    print(
        "\nTraining: NO"
    )

    print(
        "Checkpoint modified: NO"
    )

    print(
        "Benchmark modified: NO"
    )

    # -----------------------------------------------------
    # Vocabulary
    # -----------------------------------------------------

    tokenizer = V75Tokenizer(
        VOCABULARY_FILE
    )

    print(
        f"\nVocabulary size: "
        f"{tokenizer.vocab_size}"
    )

    print(
        f"<SEP>: "
        f"{tokenizer.sep_id}"
    )

    # -----------------------------------------------------
    # Model
    # -----------------------------------------------------

    model = SemanticPairTransformerV7(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
    ).to(DEVICE)

    state_dict = torch.load(
        CHECKPOINT_FILE,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(
        state_dict
    )

    model.eval()

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Model parameters: "
        f"{parameter_count:,}"
    )

    # -----------------------------------------------------
    # Benchmark
    # -----------------------------------------------------

    records = load_benchmark()

    print(
        f"\nBenchmark records: "
        f"{len(records)}"
    )

    # -----------------------------------------------------
    # Evaluation
    # -----------------------------------------------------

    results = []

    with torch.no_grad():

        for index, record in enumerate(
            records,
            start=1,
        ):

            encoded = tokenizer.encode_pair(
                record["text_a"],
                record["text_b"],
            )

            logits = model(
                encoded["token_ids"],
                encoded["segment_ids"],
                encoded["attention_mask"],
            )

            probability = torch.sigmoid(
                logits
            ).item()

            predicted = (
                1
                if probability >= 0.5
                else 0
            )

            expected = int(
                record["label"]
            )

            correct = (
                predicted == expected
            )

            results.append(
                {
                    "index": index,
                    "text_a": record["text_a"],
                    "text_b": record["text_b"],
                    "expected": expected,
                    "predicted": predicted,
                    "probability_same": probability,
                    "correct": correct,
                }
            )

            status = (
                "PASS"
                if correct
                else "FAIL"
            )

            print(
                f"\n[{index:02d}] {status}"
            )

            print(
                f"Expected: "
                f"{label_name(expected)}"
            )

            print(
                f"Predicted: "
                f"{label_name(predicted)}"
            )

            print(
                f"P(SAME): "
                f"{probability:.4f}"
            )

            print(
                f"A: "
                f"{record['text_a']}"
            )

            print(
                f"B: "
                f"{record['text_b']}"
            )

    # -----------------------------------------------------
    # Overall metrics
    # -----------------------------------------------------

    total = len(results)

    correct_total = sum(
        1
        for result in results
        if result["correct"]
    )

    overall_accuracy = (
        correct_total / total
    ) * 100

    same_results = [
        result
        for result in results
        if result["expected"] == 1
    ]

    different_results = [
        result
        for result in results
        if result["expected"] == 0
    ]

    same_correct = sum(
        1
        for result in same_results
        if result["correct"]
    )

    different_correct = sum(
        1
        for result in different_results
        if result["correct"]
    )

    same_accuracy = (
        same_correct
        / len(same_results)
        * 100
    )

    different_accuracy = (
        different_correct
        / len(different_results)
        * 100
    )

    # -----------------------------------------------------
    # Confidence
    # -----------------------------------------------------

    correct_same_probabilities = [
        r["probability_same"]
        for r in results
        if r["expected"] == 1
        and r["correct"]
    ]

    failed_same_probabilities = [
        r["probability_same"]
        for r in results
        if r["expected"] == 1
        and not r["correct"]
    ]

    correct_different_probabilities = [
        r["probability_same"]
        for r in results
        if r["expected"] == 0
        and r["correct"]
    ]

    failed_different_probabilities = [
        r["probability_same"]
        for r in results
        if r["expected"] == 0
        and not r["correct"]
    ]

    def average(values):

        if not values:
            return None

        return sum(values) / len(values)

    # -----------------------------------------------------
    # Failures
    # -----------------------------------------------------

    failures = [
        result
        for result in results
        if not result["correct"]
    ]

    # -----------------------------------------------------
    # Final report
    # -----------------------------------------------------

    print(
        "\n\n"
        + "=" * 72
    )

    print(
        "V7.5 PROTECTED BENCHMARK RESULTS"
    )

    print(
        "=" * 72
    )

    print(
        f"\nOverall: "
        f"{correct_total}/{total} "
        f"= {overall_accuracy:.2f}%"
    )

    print(
        f"SAME: "
        f"{same_correct}/{len(same_results)} "
        f"= {same_accuracy:.2f}%"
    )

    print(
        f"DIFFERENT: "
        f"{different_correct}/"
        f"{len(different_results)} "
        f"= {different_accuracy:.2f}%"
    )

    print(
        "\nConfidence analysis:"
    )

    print(
        "Correct SAME avg P(SAME): "
        f"{average(correct_same_probabilities):.4f}"
        if correct_same_probabilities
        else "Correct SAME avg P(SAME): N/A"
    )

    print(
        "Failed SAME avg P(SAME): "
        f"{average(failed_same_probabilities):.4f}"
        if failed_same_probabilities
        else "Failed SAME avg P(SAME): N/A"
    )

    print(
        "Correct DIFFERENT avg P(SAME): "
        f"{average(correct_different_probabilities):.4f}"
        if correct_different_probabilities
        else "Correct DIFFERENT avg P(SAME): N/A"
    )

    print(
        "Failed DIFFERENT avg P(SAME): "
        f"{average(failed_different_probabilities):.4f}"
        if failed_different_probabilities
        else "Failed DIFFERENT avg P(SAME): N/A"
    )

    print(
        f"\nFailures: "
        f"{len(failures)}"
    )

    if failures:

        print(
            "\nFailure details:"
        )

        for failure in failures:

            print(
                f"\n[{failure['index']:02d}]"
            )

            print(
                f"Expected: "
                f"{label_name(failure['expected'])}"
            )

            print(
                f"Predicted: "
                f"{label_name(failure['predicted'])}"
            )

            print(
                f"P(SAME): "
                f"{failure['probability_same']:.4f}"
            )

            print(
                f"A: "
                f"{failure['text_a']}"
            )

            print(
                f"B: "
                f"{failure['text_b']}"
            )

    print(
        "\n"
        + "=" * 72
    )

    print(
        "PROTECTED BENCHMARK COMPLETE"
    )

    print(
        "=" * 72
    )

    print(
        "\nNo training performed."
    )

    print(
        "No checkpoint modification performed."
    )

    print(
        "Protected benchmark was read-only."
    )


if __name__ == "__main__":
    main()