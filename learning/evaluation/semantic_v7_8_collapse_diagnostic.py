
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.semantic_pair_transformer_v7 import (
    SemanticPairTransformerV7,
)


# =========================================================
# Configuration
# =========================================================

AI_CORE_DIR = PROJECT_ROOT / "ai_core"
DATASET_DIR = PROJECT_ROOT / "learning" / "dataset"

MODELS = {
    "V7.5": {
        "checkpoint": (
            AI_CORE_DIR / "semantic_pair_transformer_v7_5.pt"
        ),
        "vocabulary": (
            AI_CORE_DIR
            / "semantic_pair_transformer_v7_5_vocabulary.json"
        ),
    },
    "V7.8": {
        "checkpoint": (
            AI_CORE_DIR / "semantic_pair_transformer_v7_8.pt"
        ),
        "vocabulary": (
            AI_CORE_DIR
            / "semantic_pair_transformer_v7_8_vocabulary.json"
        ),
    },
}

BASE_FILES = [
    "semantic_pairs.jsonl",
    "paraphrase_pairs.jsonl",
    "semantic_targeted_v3_pairs.jsonl",
    "semantic_positive_augmentation_v7_1.jsonl",
    "semantic_targeted_v7_2_pairs.jsonl",
    "semantic_entity_generalization_v7_4.jsonl",
    "semantic_relation_equivalence_v7_5.jsonl",
]

HARD_NEGATIVE_FILE = "semantic_hard_negative_v5_pairs.jsonl"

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

class DiagnosticTokenizer:

    def __init__(self, vocabulary_path):
        with vocabulary_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        mapping = data.get("token_to_id")

        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(
                f"Invalid token_to_id mapping: {vocabulary_path}"
            )

        self.token_to_id = {
            str(token): int(token_id)
            for token, token_id in mapping.items()
        }

        self.pad_id = self.token_to_id["<PAD>"]
        self.unk_id = self.token_to_id["<UNK>"]
        self.vocab_size = len(self.token_to_id)

        if set(self.token_to_id.values()) != set(
            range(self.vocab_size)
        ):
            raise ValueError(
                f"Non-contiguous vocabulary: {vocabulary_path}"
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
# Dataset loading
# =========================================================

def normalize_label(value):
    if isinstance(value, str):
        value = value.strip().upper()

        if value == "SAME":
            return 1

        if value == "DIFFERENT":
            return 0

    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
    ):
        if value == 1:
            return 1

        if value == 0:
            return 0

    raise ValueError(f"Unsupported label: {value!r}")


def load_jsonl(filename, source_name):
    path = DATASET_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            raw = json.loads(line)

            if (
                isinstance(raw.get("text_a"), str)
                and isinstance(raw.get("text_b"), str)
            ):
                text_a = raw["text_a"]
                text_b = raw["text_b"]

            elif (
                isinstance(raw.get("sentence_a"), str)
                and isinstance(raw.get("sentence_b"), str)
            ):
                text_a = raw["sentence_a"]
                text_b = raw["sentence_b"]

            else:
                raise ValueError(
                    f"{filename}:{line_number}: "
                    "missing text_a/text_b or "
                    "sentence_a/sentence_b"
                )

            if "label" not in raw:
                raise ValueError(
                    f"{filename}:{line_number}: missing label"
                )

            records.append({
                "text_a": text_a.strip(),
                "text_b": text_b.strip(),
                "label": normalize_label(raw["label"]),
                "source": source_name,
                "line": line_number,
            })

    return records


def load_datasets():
    base_records = []

    for filename in BASE_FILES:
        base_records.extend(
            load_jsonl(filename, filename)
        )

    hard_negatives = load_jsonl(
        HARD_NEGATIVE_FILE,
        "HARD_NEGATIVES_ONLY",
    )

    base_counts = Counter(
        record["label"]
        for record in base_records
    )

    hard_counts = Counter(
        record["label"]
        for record in hard_negatives
    )

    if len(base_records) != 344:
        raise ValueError(
            f"Expected 344 base pairs; found {len(base_records)}."
        )

    if base_counts != Counter({1: 253, 0: 91}):
        raise ValueError(
            f"Unexpected base labels: {dict(base_counts)}"
        )

    if len(hard_negatives) != 20:
        raise ValueError(
            f"Expected 20 hard negatives; "
            f"found {len(hard_negatives)}."
        )

    if hard_counts != Counter({0: 20}):
        raise ValueError(
            f"Hard negatives must all be DIFFERENT: "
            f"{dict(hard_counts)}"
        )

    return base_records, hard_negatives


# =========================================================
# Model loading and inference
# =========================================================

def load_model(model_name):
    config = MODELS[model_name]

    for key in ("checkpoint", "vocabulary"):
        if not config[key].is_file():
            raise FileNotFoundError(
                f"{model_name} {key} not found: {config[key]}"
            )

    tokenizer = DiagnosticTokenizer(config["vocabulary"])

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
        config["checkpoint"],
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model, tokenizer


def predict(model, tokenizer, record):
    encoded = tokenizer.encode_pair(
        record["text_a"],
        record["text_b"],
    )

    with torch.no_grad():
        logits = model(
            encoded["token_ids"].to(DEVICE),
            encoded["segment_ids"].to(DEVICE),
            encoded["attention_mask"].to(DEVICE),
        ).reshape(-1)

        logit = logits[0].item()
        probability = torch.sigmoid(logits[0]).item()

    predicted = 1 if probability >= 0.5 else 0

    return {
        "logit": logit,
        "probability_same": probability,
        "predicted": predicted,
        "correct": predicted == record["label"],
    }


def evaluate(model, tokenizer, records):
    results = []

    for record in records:
        result = predict(model, tokenizer, record)

        results.append({
            **record,
            **result,
        })

    return results


# =========================================================
# Reporting
# =========================================================

def label_name(label):
    return "SAME" if label == 1 else "DIFFERENT"


def percentage(correct, total):
    return 100.0 * correct / total if total else 0.0


def print_metrics(title, results):
    same = [r for r in results if r["label"] == 1]
    different = [r for r in results if r["label"] == 0]

    correct = sum(r["correct"] for r in results)
    same_correct = sum(r["correct"] for r in same)
    different_correct = sum(r["correct"] for r in different)

    predicted_counts = Counter(
        r["predicted"] for r in results
    )

    average_probability = (
        sum(r["probability_same"] for r in results)
        / len(results)
        if results else 0.0
    )

    average_logit = (
        sum(r["logit"] for r in results)
        / len(results)
        if results else 0.0
    )

    print(f"\n{title}")
    print("-" * 76)

    print(
        f"Overall: {correct}/{len(results)} "
        f"({percentage(correct, len(results)):.2f}%)"
    )

    print(
        f"SAME: {same_correct}/{len(same)} "
        f"({percentage(same_correct, len(same)):.2f}%)"
    )

    print(
        f"DIFFERENT: {different_correct}/{len(different)} "
        f"({percentage(different_correct, len(different)):.2f}%)"
    )

    print(
        f"Predicted SAME: {predicted_counts.get(1, 0)}"
    )

    print(
        f"Predicted DIFFERENT: {predicted_counts.get(0, 0)}"
    )

    print(f"Average P(SAME): {average_probability:.4f}")
    print(f"Average logit: {average_logit:.4f}")

    for expected_label in (1, 0):
        subset = [
            r for r in results
            if r["label"] == expected_label
        ]

        if not subset:
            continue

        avg_probability = sum(
            r["probability_same"] for r in subset
        ) / len(subset)

        avg_logit = sum(
            r["logit"] for r in subset
        ) / len(subset)

        print(
            f"Expected {label_name(expected_label)}: "
            f"avg P(SAME)={avg_probability:.4f}, "
            f"avg logit={avg_logit:.4f}"
        )


def print_source_metrics(model_name, results):
    grouped = defaultdict(list)

    for result in results:
        grouped[result["source"]].append(result)

    print(f"\n{model_name}: RESULTS BY DATA SOURCE")
    print("-" * 94)

    print(
        f"{'Source':48} "
        f"{'N':>4} "
        f"{'Correct':>7} "
        f"{'Accuracy':>9} "
        f"{'Pred SAME':>10} "
        f"{'Avg P(SAME)':>12}"
    )

    for source, items in grouped.items():
        correct = sum(r["correct"] for r in items)

        predicted_same = sum(
            r["predicted"] == 1 for r in items
        )

        avg_probability = sum(
            r["probability_same"] for r in items
        ) / len(items)

        print(
            f"{source[:48]:48} "
            f"{len(items):4d} "
            f"{correct:7d} "
            f"{percentage(correct, len(items)):8.2f}% "
            f"{predicted_same:10d} "
            f"{avg_probability:12.4f}"
        )


def print_transition_analysis(v75_results, v78_results):
    print("\nV7.5 -> V7.8 PREDICTION TRANSITIONS")
    print("-" * 76)

    if len(v75_results) != len(v78_results):
        raise ValueError("Prediction record counts do not match.")

    transitions = Counter()
    changed_examples = []

    for old, new in zip(v75_results, v78_results):
        identity_keys = (
            "text_a",
            "text_b",
            "label",
            "source",
            "line",
        )

        if any(old[key] != new[key] for key in identity_keys):
            raise ValueError(
                "Model results are not aligned to the same records."
            )

        transitions[
            (
                old["label"],
                old["predicted"],
                new["predicted"],
            )
        ] += 1

        if old["predicted"] != new["predicted"]:
            changed_examples.append((old, new))

    for expected in (1, 0):
        print(f"\nExpected {label_name(expected)}:")

        for old_prediction in (1, 0):
            for new_prediction in (1, 0):
                count = transitions.get(
                    (expected, old_prediction, new_prediction),
                    0,
                )

                print(
                    f"  V7.5 {label_name(old_prediction):9} "
                    f"-> V7.8 {label_name(new_prediction):9}: "
                    f"{count}"
                )

    print(
        f"\nChanged predictions: "
        f"{len(changed_examples)}/{len(v75_results)}"
    )

    for old, new in changed_examples:
        print(
            f"\n[{old['source']} line {old['line']}] "
            f"Expected={label_name(old['label'])}"
        )

        print(
            f"V7.5: {label_name(old['predicted'])}, "
            f"P(SAME)={old['probability_same']:.4f}, "
            f"logit={old['logit']:.4f}"
        )

        print(
            f"V7.8: {label_name(new['predicted'])}, "
            f"P(SAME)={new['probability_same']:.4f}, "
            f"logit={new['logit']:.4f}"
        )

        print(f"A: {old['text_a']}")
        print(f"B: {old['text_b']}")


# =========================================================
# Main
# =========================================================

def main():
    print("=" * 88)
    print("V7.8 CLASSIFICATION COLLAPSE DIAGNOSTIC")
    print("=" * 88)

    print("Training: NO")
    print("Checkpoint modification: NO")
    print("Dataset modification: NO")
    print("Protected benchmark loaded: NO")

    base_records, hard_negatives = load_datasets()

    all_records = base_records + hard_negatives

    print(f"\nBase records: {len(base_records)}")
    print(f"Hard-negative records: {len(hard_negatives)}")
    print(f"Combined records: {len(all_records)}")

    print(
        "Base labels:",
        dict(Counter(r["label"] for r in base_records)),
    )

    print(
        "Hard-negative labels:",
        dict(Counter(r["label"] for r in hard_negatives)),
    )

    all_results = {}

    for model_name in ("V7.5", "V7.8"):
        print(f"\nLoading {model_name}...")

        model, tokenizer = load_model(model_name)

        print(f"Vocabulary size: {tokenizer.vocab_size}")

        all_results[model_name] = evaluate(
            model,
            tokenizer,
            all_records,
        )

    for model_name in ("V7.5", "V7.8"):
        results = all_results[model_name]

        print_metrics(
            f"{model_name}: ALL 364 RECORDS",
            results,
        )

        print_metrics(
            f"{model_name}: ORIGINAL 344 BASE RECORDS",
            results[:len(base_records)],
        )

        print_metrics(
            f"{model_name}: 20 HARD NEGATIVES ONLY",
            results[len(base_records):],
        )

        print_source_metrics(model_name, results)

    print_transition_analysis(
        all_results["V7.5"],
        all_results["V7.8"],
    )

    print("\nV7.8 HARD-NEGATIVE PREDICTIONS")
    print("-" * 76)

    for result in all_results["V7.8"][-len(hard_negatives):]:
        status = "PASS" if result["correct"] else "FAIL"

        print(
            f"\n[{status}] "
            f"Expected={label_name(result['label'])}, "
            f"Predicted={label_name(result['predicted'])}"
        )

        print(
            f"P(SAME)={result['probability_same']:.4f}, "
            f"logit={result['logit']:.4f}"
        )

        print(f"A: {result['text_a']}")
        print(f"B: {result['text_b']}")

    print("\n" + "=" * 88)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 88)

    print("No training performed.")
    print("No checkpoint modified.")
    print("No dataset modified.")
    print("Protected benchmark not loaded.")


if __name__ == "__main__":
    main()
