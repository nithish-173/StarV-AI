
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7
from learning.dataset.semantic_pair_tokenizer_v7 import SemanticPairTokenizerV7
from learning.evaluation.semantic_controlled_factor_benchmark_v7_5 import BENCHMARK


DEVICE = torch.device("cpu")
MAX_SEQUENCE_LENGTH = 256

MODEL_CONFIGS = {
    "V7.5": {
        "checkpoint": PROJECT_ROOT / "ai_core" / "semantic_pair_transformer_v7_5.pt",
        "vocabulary": PROJECT_ROOT / "ai_core" / "semantic_pair_transformer_v7_5_vocabulary.json",
    },
    "V7.9": {
        "checkpoint": PROJECT_ROOT / "ai_core" / "semantic_pair_transformer_v7_9.pt",
        "vocabulary": PROJECT_ROOT / "ai_core" / "semantic_pair_transformer_v7_9_vocabulary.json",
    },
}


def load_model(model_name, config):
    for path in config.values():
        if not path.is_file():
            raise FileNotFoundError(f"{model_name}: file not found:\n{path}")

    with config["vocabulary"].open("r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    token_to_id = {
        str(token): int(token_id)
        for token, token_id in vocabulary["token_to_id"].items()
    }

    vocab_size = len(token_to_id)

    if set(token_to_id.values()) != set(range(vocab_size)):
        raise ValueError(f"Invalid vocabulary IDs: {config['vocabulary']}")

    tokenizer = SemanticPairTokenizerV7()
    tokenizer.token_to_id = token_to_id
    tokenizer.id_to_token = {
        token_id: token for token, token_id in token_to_id.items()
    }

    model = SemanticPairTransformerV7(
        vocab_size=vocab_size,
        embedding_dim=128,
        num_heads=4,
        num_layers=2,
        feedforward_dim=256,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=0.1,
    ).to(DEVICE)

    state_dict = torch.load(
        config["checkpoint"],
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()

    print(f"{model_name}: loaded {vocab_size} vocabulary tokens")
    return model, tokenizer


def predict(model, tokenizer, sentence_a, sentence_b):
    encoded = tokenizer.encode_pair(
        sentence_a,
        sentence_b,
        max_length=MAX_SEQUENCE_LENGTH,
    )

    def batch_tensor(value):
        tensor = torch.as_tensor(value, dtype=torch.long, device=DEVICE)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        return tensor

    token_ids = batch_tensor(encoded["token_ids"])
    segment_ids = batch_tensor(encoded["segment_ids"])
    attention_mask = batch_tensor(encoded["attention_mask"])

    with torch.no_grad():
        logits = model(token_ids, segment_ids, attention_mask)
        probability_same = torch.sigmoid(logits.reshape(-1)[0]).item()

    return probability_same


def label_name(label):
    return "SAME" if label == 1 else "DIFFERENT"


def main():
    print("=" * 76)
    print("V7.5 vs V7.9 — ERROR PATTERN ANALYSIS")
    print("=" * 76)
    print("Training: NO")
    print("Checkpoint modification: NO")
    print("Benchmark modification: NO")

    if len(BENCHMARK) != 48:
        raise ValueError(f"Expected 48 benchmark records, got {len(BENCHMARK)}")

    model_results = {}

    for model_name, config in MODEL_CONFIGS.items():
        print(f"\nLoading {model_name}...")
        model, tokenizer = load_model(model_name, config)
        results = []

        for record in BENCHMARK:
            probability = predict(
                model,
                tokenizer,
                record["sentence_a"],
                record["sentence_b"],
            )

            predicted = 1 if probability >= 0.5 else 0
            expected = record["label"]

            results.append({
                **record,
                "probability_same": probability,
                "predicted": predicted,
                "correct": predicted == expected,
            })

        model_results[model_name] = results
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # Compare the same benchmark examples across both models.
    comparisons = []

    for old, new in zip(model_results["V7.5"], model_results["V7.9"]):
        if old["id"] != new["id"]:
            raise ValueError("Benchmark record order differs between models.")

        comparisons.append({
            "id": old["id"],
            "factor": old["factor"],
            "category": old["category"],
            "label": old["label"],
            "v75_correct": old["correct"],
            "v79_correct": new["correct"],
            "v75_probability": old["probability_same"],
            "v79_probability": new["probability_same"],
            "sentence_a": old["sentence_a"],
            "sentence_b": old["sentence_b"],
        })

    print("\n" + "=" * 76)
    print("1. OVERALL SUMMARY")
    print("=" * 76)

    for model_name, results in model_results.items():
        correct = sum(item["correct"] for item in results)
        print(f"{model_name}: {correct}/48 = {correct / 48 * 100:.2f}%")

    transitions = Counter()

    for item in comparisons:
        if item["v75_correct"] and item["v79_correct"]:
            transitions["Both correct"] += 1
        elif item["v75_correct"]:
            transitions["V7.5 only correct"] += 1
        elif item["v79_correct"]:
            transitions["V7.9 only correct"] += 1
        else:
            transitions["Both wrong"] += 1

    print("\nOutcome transitions:")
    for name in (
        "Both correct",
        "V7.5 only correct",
        "V7.9 only correct",
        "Both wrong",
    ):
        print(f"  {name}: {transitions[name]}")

    print("\n" + "=" * 76)
    print("2. ERROR COUNTS BY CONTROLLED FACTOR")
    print("=" * 76)

    factors = sorted({item["factor"] for item in comparisons})

    for factor in factors:
        group = [item for item in comparisons if item["factor"] == factor]
        old_errors = sum(not item["v75_correct"] for item in group)
        new_errors = sum(not item["v79_correct"] for item in group)

        print(
            f"{factor}: "
            f"V7.5 errors={old_errors}/{len(group)}, "
            f"V7.9 errors={new_errors}/{len(group)}"
        )

    print("\n" + "=" * 76)
    print("3. ERROR COUNTS BY CATEGORY")
    print("=" * 76)

    categories = sorted({item["category"] for item in comparisons})

    for category in categories:
        group = [item for item in comparisons if item["category"] == category]
        old_errors = sum(not item["v75_correct"] for item in group)
        new_errors = sum(not item["v79_correct"] for item in group)

        print(
            f"{category}: "
            f"V7.5 errors={old_errors}/{len(group)}, "
            f"V7.9 errors={new_errors}/{len(group)}"
        )

    print("\n" + "=" * 76)
    print("4. V7.9 REGRESSIONS")
    print("Pairs V7.5 got right but V7.9 got wrong")
    print("=" * 76)

    regressions = [item for item in comparisons
                   if item["v75_correct"] and not item["v79_correct"]]

    for item in regressions:
        print(f"\n[{item['id']}] {item['factor']} / {item['category']}")
        print(f"Expected: {label_name(item['label'])}")
        print(
            f"V7.5 P(SAME): {item['v75_probability']:.4f} | "
            f"V7.9 P(SAME): {item['v79_probability']:.4f}"
        )
        print(f"A: {item['sentence_a']}")
        print(f"B: {item['sentence_b']}")

    print("\n" + "=" * 76)
    print("5. V7.9 IMPROVEMENTS")
    print("Pairs V7.5 got wrong but V7.9 got right")
    print("=" * 76)

    improvements = [item for item in comparisons
                    if not item["v75_correct"] and item["v79_correct"]]

    if not improvements:
        print("No V7.9-only correct pairs.")
    else:
        for item in improvements:
            print(f"\n[{item['id']}] {item['factor']} / {item['category']}")
            print(f"Expected: {label_name(item['label'])}")
            print(
                f"V7.5 P(SAME): {item['v75_probability']:.4f} | "
                f"V7.9 P(SAME): {item['v79_probability']:.4f}"
            )
            print(f"A: {item['sentence_a']}")
            print(f"B: {item['sentence_b']}")

    print("\n" + "=" * 76)
    print("6. LOW-CONFIDENCE PREDICTIONS")
    print("Probability closest to the 0.5 decision threshold")
    print("=" * 76)

    for model_name, results in model_results.items():
        print(f"\n{model_name}:")
        uncertain = sorted(
            results,
            key=lambda item: abs(item["probability_same"] - 0.5),
        )[:8]

        for item in uncertain:
            print(
                f"[{item['id']}] expected={label_name(item['label'])}, "
                f"predicted={label_name(item['predicted'])}, "
                f"P(SAME)={item['probability_same']:.4f}, "
                f"correct={item['correct']}"
            )
            print(f"  A: {item['sentence_a']}")
            print(f"  B: {item['sentence_b']}")

    print("\n" + "=" * 76)
    print("ANALYSIS COMPLETE — NO TRAINING OR FILE MODIFICATION")
    print("=" * 76)


if __name__ == "__main__":
    main()
