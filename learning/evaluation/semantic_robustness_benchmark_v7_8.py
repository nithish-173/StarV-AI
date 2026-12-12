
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
    / "semantic_pair_transformer_v7_8.pt"
)

VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_8_vocabulary.json"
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

EXPECTED_BENCHMARK_SIZE = 40
EXPECTED_SAME_COUNT = 24
EXPECTED_DIFFERENT_COUNT = 16


# =========================================================
# Tokenizer
# =========================================================

class V78Tokenizer:

    def __init__(self, vocabulary_file):
        with open(
            vocabulary_file,
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        self.token_to_id = {
            str(token): int(token_id)
            for token, token_id
            in data["token_to_id"].items()
        }

        self.pad_id = self.token_to_id["<PAD>"]
        self.unk_id = self.token_to_id["<UNK>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]
        self.sep_id = self.token_to_id["<SEP>"]

        self.vocab_size = len(self.token_to_id)

        if set(self.token_to_id.values()) != set(
            range(self.vocab_size)
        ):
            raise ValueError(
                "Vocabulary token IDs must be contiguous "
                "from zero."
            )

    def tokenize(self, text):
        return text.lower().strip().split()

    def encode_pair(self, text_a, text_b):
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

        token_ids = token_ids[:MAX_SEQUENCE_LENGTH]
        segment_ids = segment_ids[:MAX_SEQUENCE_LENGTH]

        attention_mask = [1] * len(token_ids)

        padding_length = (
            MAX_SEQUENCE_LENGTH - len(token_ids)
        )

        if padding_length > 0:
            token_ids += [self.pad_id] * padding_length
            segment_ids += [0] * padding_length
            attention_mask += [0] * padding_length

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
# Load protected benchmark
# =========================================================

def load_benchmark():
    records = []

    with open(
        BENCHMARK_FILE,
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

            if not all(
                key in record
                for key in ("text_a", "text_b", "label")
            ):
                raise ValueError(
                    "Invalid benchmark record "
                    f"at line {line_number}."
                )

            if not isinstance(record["text_a"], str):
                raise ValueError(
                    f"Invalid text_a at line {line_number}."
                )

            if not isinstance(record["text_b"], str):
                raise ValueError(
                    f"Invalid text_b at line {line_number}."
                )

            label = record["label"]

            if isinstance(label, bool) or label not in (0, 1):
                raise ValueError(
                    f"Invalid label at line {line_number}: "
                    f"{label!r}"
                )

            records.append({
                "text_a": record["text_a"],
                "text_b": record["text_b"],
                "label": int(label),
            })

    if len(records) != EXPECTED_BENCHMARK_SIZE:
        raise ValueError(
            "Protected benchmark size changed. "
            f"Expected {EXPECTED_BENCHMARK_SIZE}, "
            f"found {len(records)}. "
            "Stop and inspect the benchmark."
        )

    same_count = sum(
        record["label"] == 1
        for record in records
    )

    different_count = sum(
        record["label"] == 0
        for record in records
    )

    if (
        same_count != EXPECTED_SAME_COUNT
        or different_count != EXPECTED_DIFFERENT_COUNT
    ):
        raise ValueError(
            "Protected benchmark label distribution changed. "
            f"SAME={same_count}, DIFFERENT={different_count}. "
            "Stop and inspect the benchmark."
        )

    return records


# =========================================================
# Label helper
# =========================================================

def label_name(label):
    return "SAME" if int(label) == 1 else "DIFFERENT"


def average(values):
    if not values:
        return None

    return sum(values) / len(values)


def format_average(values):
    value = average(values)

    if value is None:
        return "N/A"

    return f"{value:.4f}"


# =========================================================
# Main evaluation
# =========================================================

def main():
    print("=" * 72)
    print("Semantic Robustness Benchmark - V7.8")
    print("=" * 72)

    print("\nCheckpoint:")
    print(CHECKPOINT_FILE)

    print("\nVocabulary:")
    print(VOCABULARY_FILE)

    print("\nProtected benchmark:")
    print(BENCHMARK_FILE)

    print("\nTraining: NO")
    print("Checkpoint modification: NO")
    print("Benchmark modification: NO")

    # -----------------------------------------------------
    # Validate input files
    # -----------------------------------------------------

    for path in (
        CHECKPOINT_FILE,
        VOCABULARY_FILE,
        BENCHMARK_FILE,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    # -----------------------------------------------------
    # Tokenizer and vocabulary
    # -----------------------------------------------------

    tokenizer = V78Tokenizer(VOCABULARY_FILE)

    print(f"\nVocabulary size: {tokenizer.vocab_size}")
    print(f"<SEP> token ID: {tokenizer.sep_id}")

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

    model.load_state_dict(state_dict)
    model.eval()

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Model parameters: {parameter_count:,}")

    # -----------------------------------------------------
    # Protected benchmark
    # -----------------------------------------------------

    records = load_benchmark()

    print(f"\nBenchmark records: {len(records)}")
    print("Expected labels: SAME=24, DIFFERENT=16")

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
                encoded["token_ids"].to(DEVICE),
                encoded["segment_ids"].to(DEVICE),
                encoded["attention_mask"].to(DEVICE),
            )

            probability = torch.sigmoid(
                logits.reshape(-1)[0]
            ).item()

            predicted = (
                1 if probability >= 0.5 else 0
            )

            expected = record["label"]
            correct = predicted == expected

            result = {
                "index": index,
                "text_a": record["text_a"],
                "text_b": record["text_b"],
                "expected": expected,
                "predicted": predicted,
                "probability_same": probability,
                "correct": correct,
            }

            results.append(result)

            status = "PASS" if correct else "FAIL"

            print(f"\n[{index:02d}] {status}")
            print(f"Expected: {label_name(expected)}")
            print(f"Predicted: {label_name(predicted)}")
            print(f"P(SAME): {probability:.4f}")
            print(f"A: {record['text_a']}")
            print(f"B: {record['text_b']}")

    # -----------------------------------------------------
    # Overall metrics
    # -----------------------------------------------------

    total = len(results)

    correct_total = sum(
        result["correct"]
        for result in results
    )

    overall_accuracy = (
        100.0 * correct_total / total
        if total
        else 0.0
    )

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
        result["correct"]
        for result in same_results
    )

    different_correct = sum(
        result["correct"]
        for result in different_results
    )

    same_accuracy = (
        100.0 * same_correct / len(same_results)
        if same_results
        else 0.0
    )

    different_accuracy = (
        100.0 * different_correct / len(different_results)
        if different_results
        else 0.0
    )

    # -----------------------------------------------------
    # Confidence analysis
    # -----------------------------------------------------

    correct_same_probabilities = [
        result["probability_same"]
        for result in results
        if result["expected"] == 1
        and result["correct"]
    ]

    failed_same_probabilities = [
        result["probability_same"]
        for result in results
        if result["expected"] == 1
        and not result["correct"]
    ]

    correct_different_probabilities = [
        result["probability_same"]
        for result in results
        if result["expected"] == 0
        and result["correct"]
    ]

    failed_different_probabilities = [
        result["probability_same"]
        for result in results
        if result["expected"] == 0
        and not result["correct"]
    ]

    # -----------------------------------------------------
    # Failure list
    # -----------------------------------------------------

    failures = [
        result
        for result in results
        if not result["correct"]
    ]

    # -----------------------------------------------------
    # Final report
    # -----------------------------------------------------

    print("\n\n" + "=" * 72)
    print("V7.8 PROTECTED BENCHMARK RESULTS")
    print("=" * 72)

    print(
        f"\nOverall: {correct_total}/{total} "
        f"= {overall_accuracy:.2f}%"
    )

    print(
        f"SAME: {same_correct}/{len(same_results)} "
        f"= {same_accuracy:.2f}%"
    )

    print(
        f"DIFFERENT: {different_correct}/"
        f"{len(different_results)} "
        f"= {different_accuracy:.2f}%"
    )

    print("\nConfidence analysis:")

    print(
        "Correct SAME avg P(SAME): "
        f"{format_average(correct_same_probabilities)}"
    )

    print(
        "Failed SAME avg P(SAME): "
        f"{format_average(failed_same_probabilities)}"
    )

    print(
        "Correct DIFFERENT avg P(SAME): "
        f"{format_average(correct_different_probabilities)}"
    )

    print(
        "Failed DIFFERENT avg P(SAME): "
        f"{format_average(failed_different_probabilities)}"
    )

    print(f"\nFailures: {len(failures)}")

    if failures:
        print("\nFailure details:")

        for failure in failures:
            print(f"\n[{failure['index']:02d}]")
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
            print(f"A: {failure['text_a']}")
            print(f"B: {failure['text_b']}")

    print("\n" + "=" * 72)
    print("V7.8 PROTECTED BENCHMARK COMPLETE")
    print("=" * 72)

    print("\nNo training performed.")
    print("No checkpoint modification performed.")
    print("Protected benchmark was read-only.")


if __name__ == "__main__":
    main()
