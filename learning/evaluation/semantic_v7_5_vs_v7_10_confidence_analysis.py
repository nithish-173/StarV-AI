import json
import sys
from pathlib import Path

import torch

# ============================================================
# Project setup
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
        "checkpoint": PROJECT_ROOT / "ai_core" / "semantic_pair_transformer_v7_5.pt",
        "vocabulary": PROJECT_ROOT / "ai_core" / "semantic_pair_transformer_v7_5_vocabulary.json",
    },
    "V7.10": {
        "checkpoint": PROJECT_ROOT / "ai_core" / "semantic_pair_transformer_v7_10.pt",
        "vocabulary": PROJECT_ROOT / "ai_core" / "semantic_pair_transformer_v7_10_vocabulary.json",
    },
}

EXPECTED_TOTAL = 48
EXPECTED_SAME = 42
EXPECTED_DIFFERENT = 6


# ============================================================
# Load tokenizer
# ============================================================

def load_tokenizer(vocabulary_path):
    with vocabulary_path.open("r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    token_mapping = vocabulary.get("token_to_id")

    if not isinstance(token_mapping, dict) or not token_mapping:
        raise ValueError(f"Invalid vocabulary: {vocabulary_path}")

    token_to_id = {
        str(token): int(token_id)
        for token, token_id in token_mapping.items()
    }

    vocab_size = len(token_to_id)

    if set(token_to_id.values()) != set(range(vocab_size)):
        raise ValueError(f"Non-contiguous vocabulary IDs: {vocabulary_path}")

    for token in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", "<SEP>"):
        if token not in token_to_id:
            raise ValueError(f"Missing token {token}: {vocabulary_path}")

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

    tokenizer, vocab_size = load_tokenizer(config["vocabulary"])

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

    print(
        f"{model_name}: loaded "
        f"{sum(p.numel() for p in model.parameters()):,} parameters"
    )

    return model, tokenizer


# ============================================================
# Prediction and confidence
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
    attention_mask = to_batch_tensor(encoded["attention_mask"])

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

    # Confidence means probability assigned to the predicted class.
    confidence = (
        probability_same
        if predicted == 1
        else 1.0 - probability_same
    )

    return predicted, probability_same, confidence


def label_name(label):
    return "SAME" if label == 1 else "DIFFERENT"


# ============================================================
# Benchmark validation
# ============================================================

def validate_benchmark(records):
    if len(records) != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} records, found {len(records)}"
        )

    if len({item["id"] for item in records}) != EXPECTED_TOTAL:
        raise ValueError("Duplicate benchmark IDs detected.")

    for item in records:
        for field in (
            "id", "sentence_a", "sentence_b",
            "label", "factor", "category",
        ):
            if field not in item:
                raise ValueError(
                    f"Record {item.get('id', '?')} missing {field}"
                )

        if item["label"] not in (0, 1):
            raise ValueError(f"Invalid label: {item['id']}")

    same_count = sum(item["label"] == 1 for item in records)
    different_count = sum(item["label"] == 0 for item in records)

    if same_count != EXPECTED_SAME or different_count != EXPECTED_DIFFERENT:
        raise ValueError(
            f"Unexpected labels: SAME={same_count}, "
            f"DIFFERENT={different_count}"
        )

    return same_count, different_count


# ============================================================
# Evaluate
# ============================================================

def evaluate_model(model_name, config, records):
    model, tokenizer = load_model(model_name, config)
    results = []

    for record in records:
        predicted, probability_same, confidence = predict(
            model,
            tokenizer,
            record["sentence_a"],
            record["sentence_b"],
        )

        results.append({
            **record,
            "predicted": predicted,
            "probability_same": probability_same,
            "confidence": confidence,
            "correct": predicted == record["label"],
        })

    return results


# ============================================================
# Confidence comparison
# ============================================================

def main():
    print("=" * 76)
    print("V7.5 vs V7.10 PREDICTION CONFIDENCE ANALYSIS")
    print("=" * 76)
    print("Training: NO")
    print("Checkpoint modification: NO")
    print("Benchmark modification: NO")
    print("Device:", DEVICE)

    records = BENCHMARK
    same_count, different_count = validate_benchmark(records)

    print(f"\nBenchmark: {len(records)} pairs")
    print(f"SAME: {same_count} | DIFFERENT: {different_count}")

    all_results = {}

    for model_name, config in MODEL_CONFIGS.items():
        print(f"\nLoading {model_name}...")
        all_results[model_name] = evaluate_model(
            model_name, config, records
        )

    v75 = {item["id"]: item for item in all_results["V7.5"]}
    v710 = {item["id"]: item for item in all_results["V7.10"]}

    if set(v75) != set(v710):
        raise ValueError("Model results are not aligned by benchmark ID.")

    for model_name, results in all_results.items():
        correct = sum(item["correct"] for item in results)
        same_results = [x for x in results if x["label"] == 1]
        different_results = [x for x in results if x["label"] == 0]

        same_correct = sum(x["correct"] for x in same_results)
        different_correct = sum(x["correct"] for x in different_results)

        mean_confidence = sum(x["confidence"] for x in results) / len(results)

        print(f"\n{'-' * 76}")
        print(model_name)
        print(f"Overall: {correct}/{len(results)} ({100 * correct / len(results):.2f}%)")
        print(f"SAME: {same_correct}/{len(same_results)}")
        print(f"DIFFERENT: {different_correct}/{len(different_results)}")
        print(f"Mean predicted-class confidence: {mean_confidence:.4f}")

    print(f"\n{'=' * 76}")
    print("PAIR-LEVEL CONFIDENCE COMPARISON")
    print("=" * 76)

    both_correct = 0
    v75_only_correct = 0
    v710_only_correct = 0
    both_wrong = 0
    prediction_changes = 0

    # Pairs where V7.5 was correct but V7.10 became wrong.
    regressions = []

    for record in records:
        old = v75[record["id"]]
        new = v710[record["id"]]

        if old["correct"] and new["correct"]:
            both_correct += 1
        elif old["correct"] and not new["correct"]:
            v75_only_correct += 1
            regressions.append((old, new))
        elif not old["correct"] and new["correct"]:
            v710_only_correct += 1
        else:
            both_wrong += 1

        if old["predicted"] != new["predicted"]:
            prediction_changes += 1

        probability_delta = (
            new["probability_same"] - old["probability_same"]
        )

        print(
            f"\n[{record['id']}] {record['factor']} | "
            f"{record['category']}"
        )
        print(f"Expected: {label_name(record['label'])}")
        print(
            f"V7.5 : {label_name(old['predicted'])} | "
            f"P(SAME)={old['probability_same']:.4f} | "
            f"confidence={old['confidence']:.4f} | "
            f"{'CORRECT' if old['correct'] else 'WRONG'}"
        )
        print(
            f"V7.10: {label_name(new['predicted'])} | "
            f"P(SAME)={new['probability_same']:.4f} | "
            f"confidence={new['confidence']:.4f} | "
            f"{'CORRECT' if new['correct'] else 'WRONG'}"
        )
        print(f"Change in P(SAME): {probability_delta:+.4f}")

    print(f"\n{'=' * 76}")
    print("OUTCOME TRANSITIONS")
    print("=" * 76)
    print("Both correct:", both_correct)
    print("V7.5 only correct:", v75_only_correct)
    print("V7.10 only correct:", v710_only_correct)
    print("Both wrong:", both_wrong)
    print("Prediction changes:", prediction_changes)

    print(f"\n{'=' * 76}")
    print("REGRESSIONS: V7.5 CORRECT -> V7.10 WRONG")
    print("=" * 76)

    if not regressions:
        print("No regression pairs found.")
    else:
        for old, new in regressions:
            print(f"\n[{old['id']}] {old['factor']} | {old['category']}")
            print(f"Expected: {label_name(old['label'])}")
            print(
                f"V7.5: {label_name(old['predicted'])} "
                f"(P(SAME)={old['probability_same']:.4f}, "
                f"confidence={old['confidence']:.4f})"
            )
            print(
                f"V7.10: {label_name(new['predicted'])} "
                f"(P(SAME)={new['probability_same']:.4f}, "
                f"confidence={new['confidence']:.4f})"
            )
            print(f"A: {old['sentence_a']}")
            print(f"B: {old['sentence_b']}")

    print(f"\n{'=' * 76}")
    print("CONFIDENCE ANALYSIS COMPLETE")
    print("No training performed.")
    print("No checkpoints or benchmark data modified.")
    print("=" * 76)


if __name__ == "__main__":
    main()