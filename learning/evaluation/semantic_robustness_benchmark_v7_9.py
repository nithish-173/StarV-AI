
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_9.pt"
)

VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_9_vocabulary.json"
)

BENCHMARK_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)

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

class V79Tokenizer:

    def __init__(self, vocabulary_file):
        with vocabulary_file.open(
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

        for special_token in (
            "<PAD>",
            "<UNK>",
            "<BOS>",
            "<EOS>",
            "<SEP>",
        ):
            if special_token not in self.token_to_id:
                raise ValueError(
                    f"Missing special token: {special_token}"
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
            self.token_to_id.get(token, self.unk_id)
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
# Protected benchmark
# =========================================================

def load_benchmark():
    records = []

    with BENCHMARK_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            if not all(
                key in record
                for key in ("text_a", "text_b", "label")
            ):
                raise ValueError(
                    f"Invalid benchmark record at line {line_number}."
                )

            if (
                not isinstance(record["text_a"], str)
                or not isinstance(record["text_b"], str)
            ):
                raise ValueError(
                    f"Invalid sentence at line {line_number}."
                )

            label = record["label"]

            if (
                isinstance(label, bool)
                or not isinstance(label, int)
                or label not in (0, 1)
            ):
                raise ValueError(
                    f"Invalid label at line {line_number}: {label!r}"
                )

            records.append({
                "text_a": record["text_a"],
                "text_b": record["text_b"],
                "label": label,
            })

    if len(records) != EXPECTED_BENCHMARK_SIZE:
        raise ValueError(
            "Protected benchmark size mismatch. "
            f"Expected {EXPECTED_BENCHMARK_SIZE}, "
            f"found {len(records)}."
        )

    same_count = sum(
        record["label"] == 1 for record in records
    )

    different_count = sum(
        record["label"] == 0 for record in records
    )

    if (
        same_count != EXPECTED_SAME_COUNT
        or different_count != EXPECTED_DIFFERENT_COUNT
    ):
        raise ValueError(
            "Protected benchmark label distribution mismatch. "
            f"SAME={same_count}, DIFFERENT={different_count}."
        )

    return records


# =========================================================
# Helpers
# =========================================================

def label_name(label):
    return "SAME" if label == 1 else "DIFFERENT"


def average(values):
    return sum(values) / len(values) if values else None


def format_average(values):
    value = average(values)
    return "N/A" if value is None else f"{value:.4f}"


# =========================================================
# Evaluation
# =========================================================

def main():
    print("=" * 72)
    print("SEMANTIC ROBUSTNESS BENCHMARK - V7.9")
    print("=" * 72)

    for title, path in (
        ("Checkpoint", CHECKPOINT_FILE),
        ("Vocabulary", VOCABULARY_FILE),
        ("Protected benchmark", BENCHMARK_FILE),
    ):
        print(f"\n{title}:")
        print(path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    print("\nTraining: NO")
    print("Checkpoint modification: NO")
    print("Benchmark modification: NO")

    tokenizer = V79Tokenizer(VOCABULARY_FILE)

    print(f"\nVocabulary size: {tokenizer.vocab_size}")
    print(f"<SEP> token ID: {tokenizer.sep_id}")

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

    records = load_benchmark()

    print(f"\nBenchmark records: {len(records)}")
    print("Expected labels: SAME=24, DIFFERENT=16")

    results = []

    with torch.no_grad():
        for index, record in enumerate(records, start=1):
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

            predicted = 1 if probability >= 0.5 else 0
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
    # Metrics
    # -----------------------------------------------------

    total = len(results)
    correct_total = sum(r["correct"] for r in results)

    same_results = [
        r for r in results if r["expected"] == 1
    ]

    different_results = [
        r for r in results if r["expected"] == 0
    ]

    same_correct = sum(r["correct"] for r in same_results)
    different_correct = sum(
        r["correct"] for r in different_results
    )

    overall_accuracy = 100 * correct_total / total
    same_accuracy = 100 * same_correct / len(same_results)
    different_accuracy = (
        100 * different_correct / len(different_results)
    )

    correct_same_probabilities = [
        r["probability_same"]
        for r in results
        if r["expected"] == 1 and r["correct"]
    ]

    failed_same_probabilities = [
        r["probability_same"]
        for r in results
        if r["expected"] == 1 and not r["correct"]
    ]

    correct_different_probabilities = [
        r["probability_same"]
        for r in results
        if r["expected"] == 0 and r["correct"]
    ]

    failed_different_probabilities = [
        r["probability_same"]
        for r in results
        if r["expected"] == 0 and not r["correct"]
    ]

    failures = [
        r for r in results if not r["correct"]
    ]

    # -----------------------------------------------------
    # Report
    # -----------------------------------------------------

    print("\n\n" + "=" * 72)
    print("V7.9 PROTECTED BENCHMARK RESULTS")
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

    for failure in failures:
        print(f"\n[{failure['index']:02d}]")
        print(f"Expected: {label_name(failure['expected'])}")
        print(f"Predicted: {label_name(failure['predicted'])}")
        print(f"P(SAME): {failure['probability_same']:.4f}")
        print(f"A: {failure['text_a']}")
        print(f"B: {failure['text_b']}")

    print("\n" + "=" * 72)
    print("V7.9 PROTECTED BENCHMARK COMPLETE")
    print("=" * 72)
    print("No training performed.")
    print("No checkpoint modification performed.")
    print("Protected benchmark read-only.")


if __name__ == "__main__":
    main()
