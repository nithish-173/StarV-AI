
import json
import sys
from collections import Counter
from pathlib import Path

import torch


# ============================================================
# Project root and imports
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.semantic_pair_transformer_v7 import (
    SemanticPairTransformerV7,
)

from learning.dataset.semantic_pair_tokenizer_v7 import (
    SemanticPairTokenizerV7,
)

from learning.evaluation.semantic_controlled_factor_benchmark_v7_5 import (
    BENCHMARK,
)


# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device("cpu")

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 256
DROPOUT = 0.1

MODEL_CONFIGS = {
    "V7.5": {
        "checkpoint": (
            PROJECT_ROOT
            / "ai_core"
            / "semantic_pair_transformer_v7_5.pt"
        ),
        "vocabulary": (
            PROJECT_ROOT
            / "ai_core"
            / "semantic_pair_transformer_v7_5_vocabulary.json"
        ),
    },
    "V7.9": {
        "checkpoint": (
            PROJECT_ROOT
            / "ai_core"
            / "semantic_pair_transformer_v7_9.pt"
        ),
        "vocabulary": (
            PROJECT_ROOT
            / "ai_core"
            / "semantic_pair_transformer_v7_9_vocabulary.json"
        ),
    },
    "V7.10": {
        "checkpoint": (
            PROJECT_ROOT
            / "ai_core"
            / "semantic_pair_transformer_v7_10.pt"
        ),
        "vocabulary": (
            PROJECT_ROOT
            / "ai_core"
            / "semantic_pair_transformer_v7_10_vocabulary.json"
        ),
    },
}

EXPECTED_TOTAL = 48
EXPECTED_SAME = 42
EXPECTED_DIFFERENT = 6


# ============================================================
# Vocabulary and tokenizer
# ============================================================

def load_tokenizer(vocabulary_path):
    with vocabulary_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        vocabulary = json.load(file)

    token_mapping = vocabulary.get("token_to_id")

    if not isinstance(token_mapping, dict) or not token_mapping:
        raise ValueError(
            f"Invalid token_to_id mapping: {vocabulary_path}"
        )

    token_to_id = {
        str(token): int(token_id)
        for token, token_id in token_mapping.items()
    }

    vocab_size = len(token_to_id)

    if set(token_to_id.values()) != set(range(vocab_size)):
        raise ValueError(
            f"Non-contiguous vocabulary IDs: {vocabulary_path}"
        )

    required_tokens = (
        "<PAD>",
        "<UNK>",
        "<BOS>",
        "<EOS>",
        "<SEP>",
    )

    for token in required_tokens:
        if token not in token_to_id:
            raise ValueError(
                f"Missing token {token} in {vocabulary_path}"
            )

    tokenizer = SemanticPairTokenizerV7()
    tokenizer.token_to_id = token_to_id
    tokenizer.id_to_token = {
        token_id: token
        for token, token_id in token_to_id.items()
    }

    return tokenizer, vocab_size


# ============================================================
# Load model
# ============================================================

def load_model(model_name, config):
    for path in config.values():
        if not path.is_file():
            raise FileNotFoundError(
                f"{model_name}: required file not found:\n{path}"
            )

    tokenizer, vocab_size = load_tokenizer(
        config["vocabulary"]
    )

    model = SemanticPairTransformerV7(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
    ).to(DEVICE)

    state_dict = torch.load(
        config["checkpoint"],
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"{model_name} vocabulary size: {vocab_size}")
    print(f"{model_name} parameters: {parameter_count:,}")

    return model, tokenizer


# ============================================================
# Prediction
# ============================================================

def predict(model, tokenizer, sentence_a, sentence_b):
    encoded = tokenizer.encode_pair(
        sentence_a,
        sentence_b,
        max_length=MAX_SEQUENCE_LENGTH,
    )

    def to_batch_tensor(value):
        tensor = torch.as_tensor(
            value,
            dtype=torch.long,
            device=DEVICE,
        )

        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)

        return tensor

    token_ids = to_batch_tensor(encoded["token_ids"])
    segment_ids = to_batch_tensor(encoded["segment_ids"])
    attention_mask = to_batch_tensor(
        encoded["attention_mask"]
    )

    with torch.no_grad():
        logits = model(
            token_ids,
            segment_ids,
            attention_mask=attention_mask,
        )

        probability_same = torch.sigmoid(
            logits.reshape(-1)[0]
        ).item()

    predicted = 1 if probability_same >= 0.5 else 0

    return predicted, probability_same


# ============================================================
# Metrics
# ============================================================

def label_name(label):
    return "SAME" if label == 1 else "DIFFERENT"


def print_accuracy(results):
    total = len(results)

    if total == 0:
        print("No results.")
        return

    correct = sum(item["correct"] for item in results)

    same_results = [
        item for item in results
        if item["label"] == 1
    ]

    different_results = [
        item for item in results
        if item["label"] == 0
    ]

    same_correct = sum(
        item["correct"] for item in same_results
    )

    different_correct = sum(
        item["correct"] for item in different_results
    )

    print(
        f"Overall: {correct}/{total} "
        f"= {100 * correct / total:.2f}%"
    )

    if same_results:
        print(
            f"SAME: {same_correct}/{len(same_results)} "
            f"= {100 * same_correct / len(same_results):.2f}%"
        )

    if different_results:
        print(
            f"DIFFERENT: {different_correct}/{len(different_results)} "
            f"= {100 * different_correct / len(different_results):.2f}%"
        )


def print_group_results(results, field):
    groups = sorted({
        item[field] for item in results
    })

    for group_name in groups:
        group = [
            item for item in results
            if item[field] == group_name
        ]

        correct = sum(
            item["correct"] for item in group
        )

        print(
            f"{group_name}: {correct}/{len(group)} "
            f"= {100 * correct / len(group):.2f}%"
        )


# ============================================================
# Benchmark validation
# ============================================================

def validate_benchmark(records):
    if len(records) != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} records; "
            f"found {len(records)}."
        )

    if len({item["id"] for item in records}) != EXPECTED_TOTAL:
        raise ValueError("Duplicate benchmark IDs detected.")

    for item in records:
        required_fields = (
            "id",
            "sentence_a",
            "sentence_b",
            "label",
            "factor",
            "category",
        )

        for field in required_fields:
            if field not in item:
                raise ValueError(
                    f"Benchmark record missing {field}: {item}"
                )

        if item["label"] not in (0, 1):
            raise ValueError(
                f"Invalid label in benchmark record: {item['id']}"
            )

    same_count = sum(
        item["label"] == 1 for item in records
    )

    different_count = sum(
        item["label"] == 0 for item in records
    )

    if (
        same_count != EXPECTED_SAME
        or different_count != EXPECTED_DIFFERENT
    ):
        raise ValueError(
            "Unexpected benchmark label distribution: "
            f"SAME={same_count}, DIFFERENT={different_count}"
        )

    return same_count, different_count


# ============================================================
# Evaluate one model
# ============================================================

def evaluate_model(model_name, config, records):
    print("\n" + "=" * 76)
    print(f"Evaluating {model_name}")
    print("=" * 76)

    model, tokenizer = load_model(model_name, config)

    results = []

    for record in records:
        predicted, probability = predict(
            model,
            tokenizer,
            record["sentence_a"],
            record["sentence_b"],
        )

        results.append({
            **record,
            "predicted": predicted,
            "probability_same": probability,
            "correct": predicted == record["label"],
        })

    print("\nOVERALL")
    print_accuracy(results)

    print("\nCONTROLLED FACTORS")
    print_group_results(results, "factor")

    print("\nCATEGORIES")
    print_group_results(results, "category")

    failures = [
        item for item in results
        if not item["correct"]
    ]

    print(f"\nFAILURES: {len(failures)}")

    for item in failures:
        print(f"\n[{item['id']}]")
        print(f"Factor: {item['factor']}")
        print(f"Category: {item['category']}")
        print(f"Expected: {label_name(item['label'])}")
        print(f"Predicted: {label_name(item['predicted'])}")
        print(f"P(SAME): {item['probability_same']:.4f}")
        print(f"A: {item['sentence_a']}")
        print(f"B: {item['sentence_b']}")

    return results


# ============================================================
# Pair-level comparison
# ============================================================

def compare_models(model_a_name, model_a_results,
                   model_b_name, model_b_results):
    map_a = {
        item["id"]: item
        for item in model_a_results
    }

    map_b = {
        item["id"]: item
        for item in model_b_results
    }

    if set(map_a) != set(map_b):
        raise ValueError(
            f"Benchmark IDs do not match for "
            f"{model_a_name} and {model_b_name}."
        )

    both_correct = 0
    a_only_correct = 0
    b_only_correct = 0
    both_wrong = 0
    prediction_changes = 0

    print("\n" + "=" * 76)
    print(f"PAIR-LEVEL CHANGES: {model_a_name} -> {model_b_name}")
    print("=" * 76)

    for record_id in map_a:
        old = map_a[record_id]
        new = map_b[record_id]

        if old["correct"] and new["correct"]:
            both_correct += 1
        elif old["correct"] and not new["correct"]:
            a_only_correct += 1
        elif not old["correct"] and new["correct"]:
            b_only_correct += 1
        else:
            both_wrong += 1

        if old["predicted"] != new["predicted"]:
            prediction_changes += 1

            print(f"\n[{record_id}] {old['factor']}")
            print(f"Category: {old['category']}")
            print(f"Expected: {label_name(old['label'])}")

            print(
                f"{model_a_name}: {label_name(old['predicted'])} "
                f"(P(SAME)={old['probability_same']:.4f})"
            )

            print(
                f"{model_b_name}: {label_name(new['predicted'])} "
                f"(P(SAME)={new['probability_same']:.4f})"
            )

            print(f"A: {old['sentence_a']}")
            print(f"B: {old['sentence_b']}")

    print("\nOUTCOME TRANSITIONS")
    print("Both correct:", both_correct)
    print(f"{model_a_name} only correct:", a_only_correct)
    print(f"{model_b_name} only correct:", b_only_correct)
    print("Both wrong:", both_wrong)
    print("Prediction changes:", prediction_changes)


# ============================================================
# Three-model summary
# ============================================================

def print_summary(all_results):
    print("\n" + "=" * 76)
    print("THREE-MODEL SUMMARY")
    print("=" * 76)

    print(
        f"{'Model':<10}"
        f"{'Overall':<15}"
        f"{'SAME':<15}"
        f"{'DIFFERENT':<15}"
        f"{'Errors':<10}"
    )

    print("-" * 65)

    for model_name, results in all_results.items():
        total = len(results)
        correct = sum(item["correct"] for item in results)
        errors = total - correct

        same_results = [
            item for item in results
            if item["label"] == 1
        ]

        different_results = [
            item for item in results
            if item["label"] == 0
        ]

        same_correct = sum(
            item["correct"] for item in same_results
        )

        different_correct = sum(
            item["correct"] for item in different_results
        )

        overall_text = f"{correct}/{total} ({100 * correct / total:.2f}%)"
        same_text = (
            f"{same_correct}/{len(same_results)} "
            f"({100 * same_correct / len(same_results):.2f}%)"
        )
        different_text = (
            f"{different_correct}/{len(different_results)} "
            f"({100 * different_correct / len(different_results):.2f}%)"
        )

        print(
            f"{model_name:<10}"
            f"{overall_text:<15}"
            f"{same_text:<15}"
            f"{different_text:<15}"
            f"{errors:<10}"
        )


# ============================================================
# Main evaluation
# ============================================================

def main():
    print("=" * 76)
    print("V7.5 vs V7.9 vs V7.10 CONTROLLED-FACTOR COMPARISON")
    print("=" * 76)

    print("Training: NO")
    print("Checkpoint modification: NO")
    print("Benchmark modification: NO")
    print("Device:", DEVICE)

    # Use the original benchmark without modifying it.
    records = BENCHMARK
    same_count, different_count = validate_benchmark(records)

    print(f"\nBenchmark size: {len(records)}")
    print(f"SAME: {same_count}")
    print(f"DIFFERENT: {different_count}")

    all_results = {}

    for model_name, config in MODEL_CONFIGS.items():
        all_results[model_name] = evaluate_model(
            model_name,
            config,
            records,
        )

    print_summary(all_results)

    compare_models(
        "V7.5",
        all_results["V7.5"],
        "V7.9",
        all_results["V7.9"],
    )

    compare_models(
        "V7.5",
        all_results["V7.5"],
        "V7.10",
        all_results["V7.10"],
    )

    compare_models(
        "V7.9",
        all_results["V7.9"],
        "V7.10",
        all_results["V7.10"],
    )

    print("\n" + "=" * 76)
    print("THREE-MODEL EVALUATION COMPLETE")
    print("No training performed.")
    print("No checkpoints or benchmark data modified.")
    print("=" * 76)


if __name__ == "__main__":
    main()

def load_tokenizer(vocabulary_path):
    with vocabulary_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        vocabulary = json.load(file)

    token_to_id = {
        str(token): int(token_id)
        for token, token_id
        in vocabulary["token_to_id"].items()
    }

    vocab_size = len(token_to_id)

    if set(token_to_id.values()) != set(range(vocab_size)):
        raise ValueError(
            f"Non-contiguous vocabulary IDs: {vocabulary_path}"
        )

    required_tokens = (
        "<PAD>",
        "<UNK>",
        "<BOS>",
        "<EOS>",
        "<SEP>",
    )

    for token in required_tokens:
        if token not in token_to_id:
            raise ValueError(
                f"Missing token {token} in {vocabulary_path}"
            )

    tokenizer = SemanticPairTokenizerV7()

    tokenizer.token_to_id = token_to_id
    tokenizer.id_to_token = {
        token_id: token
        for token, token_id in token_to_id.items()
    }

    return tokenizer, vocab_size


# ============================================================
# Load a model
# ============================================================

def load_model(model_name, config):
    for path in config.values():
        if not path.is_file():
            raise FileNotFoundError(
                f"{model_name}: required file not found:\n{path}"
            )

    tokenizer, vocab_size = load_tokenizer(
        config["vocabulary"]
    )

    model = SemanticPairTransformerV7(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
    ).to(DEVICE)

    state_dict = torch.load(
        config["checkpoint"],
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"{model_name} vocabulary size: {vocab_size}")
    print(f"{model_name} parameters: {parameter_count:,}")

    return model, tokenizer


# ============================================================
# Prediction
# ============================================================

def predict(model, tokenizer, sentence_a, sentence_b):
    encoded = tokenizer.encode_pair(
        sentence_a,
        sentence_b,
        max_length=MAX_SEQUENCE_LENGTH,
    )

    # Tokenizer implementations can return either Python lists
    # or tensors. Normalize both forms to a [1, sequence] tensor.
    def to_batch_tensor(value):
        tensor = torch.as_tensor(
            value,
            dtype=torch.long,
            device=DEVICE,
        )

        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)

        return tensor

    token_ids = to_batch_tensor(encoded["token_ids"])
    segment_ids = to_batch_tensor(encoded["segment_ids"])
    attention_mask = to_batch_tensor(
        encoded["attention_mask"]
    )

    with torch.no_grad():
        logits = model(
            token_ids,
            segment_ids,
            attention_mask,
        )

        probability_same = torch.sigmoid(
            logits.reshape(-1)[0]
        ).item()

    predicted = 1 if probability_same >= 0.5 else 0

    return predicted, probability_same


# ============================================================
# Metrics
# ============================================================

def print_accuracy(results):
    total = len(results)
    correct = sum(item["correct"] for item in results)

    same_results = [
        item for item in results
        if item["label"] == 1
    ]

    different_results = [
        item for item in results
        if item["label"] == 0
    ]

    same_correct = sum(
        item["correct"] for item in same_results
    )

    different_correct = sum(
        item["correct"] for item in different_results
    )

    print(
        f"Overall: {correct}/{total} "
        f"= {100 * correct / total:.2f}%"
    )

    print(
        f"SAME: {same_correct}/{len(same_results)} "
        f"= {100 * same_correct / len(same_results):.2f}%"
    )

    print(
        f"DIFFERENT: {different_correct}/{len(different_results)} "
        f"= {100 * different_correct / len(different_results):.2f}%"
    )


def print_group_results(results, field):
    groups = sorted({
        item[field] for item in results
    })

    for group_name in groups:
        group = [
            item for item in results
            if item[field] == group_name
        ]

        correct = sum(
            item["correct"] for item in group
        )

        print(
            f"{group_name}: {correct}/{len(group)} "
            f"= {100 * correct / len(group):.2f}%"
        )


def label_name(label):
    return "SAME" if label == 1 else "DIFFERENT"


# ============================================================
# Main evaluation
# ============================================================

def main():
    print("=" * 76)
    print("V7.5 vs V7.9 CONTROLLED-FACTOR COMPARISON")
    print("=" * 76)

    print("Training: NO")
    print("Checkpoint modification: NO")
    print("Benchmark modification: NO")

    # The benchmark comes directly from the existing evaluator.
    records = BENCHMARK

    if len(records) != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} records; found {len(records)}."
        )

    if len({item["id"] for item in records}) != EXPECTED_TOTAL:
        raise ValueError("Duplicate benchmark IDs detected.")

    same_count = sum(
        item["label"] == 1 for item in records
    )

    different_count = sum(
        item["label"] == 0 for item in records
    )

    if (
        same_count != EXPECTED_SAME
        or different_count != EXPECTED_DIFFERENT
    ):
        raise ValueError(
            f"Unexpected label distribution: SAME={same_count}, "
            f"DIFFERENT={different_count}"
        )

    print(f"\nBenchmark size: {len(records)}")
    print(f"SAME: {same_count}")
    print(f"DIFFERENT: {different_count}")

    all_results = {}

    for model_name, config in MODEL_CONFIGS.items():
        print("\n" + "=" * 76)
        print(f"Evaluating {model_name}")
        print("=" * 76)

        model, tokenizer = load_model(
            model_name,
            config,
        )

        results = []

        for record in records:
            predicted, probability = predict(
                model,
                tokenizer,
                record["sentence_a"],
                record["sentence_b"],
            )

            results.append({
                **record,
                "predicted": predicted,
                "probability_same": probability,
                "correct": predicted == record["label"],
            })

        all_results[model_name] = results

        print("\nOVERALL")
        print_accuracy(results)

        print("\nCONTROLLED FACTORS")
        print_group_results(results, "factor")

        print("\nCATEGORIES")
        print_group_results(results, "category")

        failures = [
            item for item in results
            if not item["correct"]
        ]

        print(f"\nFAILURES: {len(failures)}")

        for item in failures:
            print(f"\n[{item['id']}]")
            print(f"Factor: {item['factor']}")
            print(f"Category: {item['category']}")
            print(f"Expected: {label_name(item['label'])}")
            print(f"Predicted: {label_name(item['predicted'])}")
            print(
                f"P(SAME): {item['probability_same']:.4f}"
            )
            print(f"A: {item['sentence_a']}")
            print(f"B: {item['sentence_b']}")

    # --------------------------------------------------------
    # Direct comparison
    # --------------------------------------------------------

    v75_results = all_results["V7.5"]
    v79_results = all_results["V7.9"]

    if [
        item["id"] for item in v75_results
    ] != [
        item["id"] for item in v79_results
    ]:
        raise ValueError(
            "The two model result lists are not aligned."
        )

    both_correct = 0
    v75_only_correct = 0
    v79_only_correct = 0
    both_wrong = 0

    print("\n" + "=" * 76)
    print("PAIR-LEVEL CHANGES: V7.5 -> V7.9")
    print("=" * 76)

    for old, new in zip(v75_results, v79_results):
        if old["correct"] and new["correct"]:
            both_correct += 1

        elif old["correct"] and not new["correct"]:
            v75_only_correct += 1

        elif not old["correct"] and new["correct"]:
            v79_only_correct += 1

        else:
            both_wrong += 1

        if old["predicted"] != new["predicted"]:
            print(f"\n[{old['id']}] {old['factor']}")
            print(f"Category: {old['category']}")
            print(f"Expected: {label_name(old['label'])}")

            print(
                f"V7.5: {label_name(old['predicted'])} "
                f"(P(SAME)={old['probability_same']:.4f})"
            )

            print(
                f"V7.9: {label_name(new['predicted'])} "
                f"(P(SAME)={new['probability_same']:.4f})"
            )

            print(f"A: {old['sentence_a']}")
            print(f"B: {old['sentence_b']}")

    print("\nOUTCOME TRANSITIONS")
    print("Both correct:", both_correct)
    print("V7.5 only correct:", v75_only_correct)
    print("V7.9 only correct:", v79_only_correct)
    print("Both wrong:", both_wrong)

    print("\n" + "=" * 76)
    print("COMPARISON COMPLETE")
    print("No training performed.")
    print("No checkpoints or benchmark data modified.")
    print("=" * 76)


if __name__ == "__main__":
    main()
