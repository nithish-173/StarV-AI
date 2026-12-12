
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "learning" / "dataset"
EVALUATION_DIR = ROOT / "learning" / "evaluation"

MODELS = {
    "V7.5": {
        "checkpoint": ROOT / "ai_core" / "semantic_pair_transformer_v7_5.pt",
        "vocabulary": ROOT / "ai_core" / "semantic_pair_transformer_v7_5_vocabulary.json",
    },
    "V7.7": {
        "checkpoint": ROOT / "ai_core" / "semantic_pair_transformer_v7_7.pt",
        "vocabulary": ROOT / "ai_core" / "semantic_pair_transformer_v7_7_vocabulary.json",
    },
}

# Training sources only. Protected benchmark load panna maattom.
TRAINING_FILES = [
    "semantic_pairs.jsonl",
    "paraphrase_pairs.jsonl",
    "semantic_targeted_v3_pairs.jsonl",
    "semantic_positive_augmentation_v7_1.jsonl",
    "semantic_targeted_v7_2_pairs.jsonl",
    "semantic_entity_generalization_v7_4.jsonl",
    "semantic_relation_equivalence_v7_5.jsonl",
]

PAIR_KEYS = [
    ("text_a", "text_b"),
    ("sentence_a", "sentence_b"),
]

MAX_SENTENCES_TO_SHOW = 40


def load_existing_evaluator():
    evaluator_path = (
        EVALUATION_DIR
        / "semantic_v7_5_vs_v7_7_diagnostic.py"
    )

    if not evaluator_path.exists():
        raise FileNotFoundError(
            f"Existing evaluator not found: {evaluator_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "existing_v75_v77_evaluator",
        evaluator_path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load the existing evaluator module."
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def normalize_text(text):
    return " ".join(text.casefold().split())


def normalize_label(value):
    if isinstance(value, str):
        value = value.strip().upper()

        if value in {"SAME", "DIFFERENT"}:
            return value

    if isinstance(value, (int, float)):
        if value == 1:
            return "SAME"

        if value == 0:
            return "DIFFERENT"

    return "INVALID_OR_MISSING"


def load_training_pairs():
    records = []

    for filename in TRAINING_FILES:
        path = DATASET_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                record = json.loads(line)
                pair = None

                for key_a, key_b in PAIR_KEYS:
                    if (
                        isinstance(record.get(key_a), str)
                        and isinstance(record.get(key_b), str)
                    ):
                        pair = (
                            record[key_a].strip(),
                            record[key_b].strip(),
                        )
                        break

                if pair is None:
                    continue

                label = normalize_label(
                    record.get("label")
                )

                if label not in {"SAME", "DIFFERENT"}:
                    continue

                records.append({
                    "file": filename,
                    "line": line_number,
                    "a": pair[0],
                    "b": pair[1],
                    "label": label,
                })

    return records


def find_mixed_label_contexts(records):
    contexts = defaultdict(list)

    for record in records:
        for sentence, other in (
            (record["a"], record["b"]),
            (record["b"], record["a"]),
        ):
            contexts[normalize_text(sentence)].append({
                **record,
                "repeated_sentence": sentence,
                "other_sentence": other,
            })

    mixed = {}

    for sentence, occurrences in contexts.items():
        labels = {
            item["label"]
            for item in occurrences
        }

        if {"SAME", "DIFFERENT"}.issubset(labels):
            mixed[sentence] = occurrences

    return mixed


def load_model_and_tokenizer(
    evaluator,
    checkpoint,
    vocabulary,
):
    """
    Matching checkpoint-um vocabulary-um load pannum.
    Vocabulary JSON-la irukkura token_to_id mapping-ai
    direct-ah tokenizer-kku assign pannum.
    """

    from learning.dataset.semantic_pair_tokenizer_v7 import (
        SemanticPairTokenizerV7,
    )

    with vocabulary.open("r", encoding="utf-8") as file:
        vocab_data = json.load(file)

    # V7.5/V7.7 vocabulary format:
    # {
    #     "version": "...",
    #     "vocabulary_size": ...,
    #     "token_to_id": {...},
    #     "id_to_token": {...}
    # }
    #
    # build_from_vocabulary_file() inga use pannala.
    # Adhu "vocabulary" key expect pannuradhu.

    mapping = vocab_data.get("token_to_id")

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(
            "Vocabulary file-la valid 'token_to_id' mapping "
            f"illai: {vocabulary}"
        )

    token_to_id = {
        str(token): int(token_id)
        for token, token_id in mapping.items()
    }

    expected_ids = set(range(len(token_to_id)))

    if set(token_to_id.values()) != expected_ids:
        raise ValueError(
            "Vocabulary token IDs zero-lendhu contiguous-ah "
            f"irukkanum: {vocabulary}"
        )

    # Existing evaluator-oda model-loading function use pannuvom.
    loaded = evaluator.load_model(
        checkpoint,
        len(token_to_id),
    )

    model = (
        loaded[0]
        if isinstance(loaded, tuple)
        else loaded
    )

    tokenizer = SemanticPairTokenizerV7()

    tokenizer.token_to_id = token_to_id
    tokenizer.id_to_token = {
        token_id: token
        for token, token_id in token_to_id.items()
    }

    model.eval()

    return model, tokenizer


def predict_probability(
    model,
    tokenizer,
    text_a,
    text_b,
):
    encoded = tokenizer.encode_pair(
        text_a,
        text_b,
    )

    token_ids = torch.tensor(
        encoded["token_ids"],
        dtype=torch.long,
    ).unsqueeze(0)

    segment_ids = torch.tensor(
        encoded["segment_ids"],
        dtype=torch.long,
    ).unsqueeze(0)

    attention_mask = torch.tensor(
        encoded["attention_mask"],
        dtype=torch.long,
    ).unsqueeze(0)

    device = next(model.parameters()).device

    token_ids = token_ids.to(device)
    segment_ids = segment_ids.to(device)
    attention_mask = attention_mask.to(device)

    with torch.inference_mode():
        logits = model(
            token_ids,
            segment_ids,
            attention_mask=attention_mask,
        )

        probability = torch.sigmoid(
            logits.reshape(-1)[0]
        ).item()

    prediction = (
        "SAME"
        if probability > 0.5
        else "DIFFERENT"
    )

    return prediction, probability


def main():
    print("=" * 76)
    print("REPEATED-SENTENCE MODEL COMPARISON — READ ONLY")
    print("=" * 76)

    print(
        "This evaluates existing training pairs, "
        "not unseen generalization."
    )
    print(
        "No training, checkpoint saving, "
        "or dataset modification."
    )
    print()

    # Required model files irukka-nu first check pannuvom.
    for name, paths in MODELS.items():
        missing = [
            str(path)
            for path in paths.values()
            if not path.exists()
        ]

        if missing:
            print(f"Missing files for {name}:")

            for path in missing:
                print(" ", path)

            print(
                "\nStop here; no model was evaluated."
            )
            return

    evaluator = load_existing_evaluator()
    records = load_training_pairs()
    mixed = find_mixed_label_contexts(records)

    print("Training pairs:", len(records))
    print(
        "Mixed-label repeated sentences:",
        len(mixed),
    )

    models = {}

    for name, paths in MODELS.items():
        print(f"\nLoading {name} checkpoint...")

        models[name] = load_model_and_tokenizer(
            evaluator,
            paths["checkpoint"],
            paths["vocabulary"],
        )

        print(f"{name} loaded.")

    results = {
        name: []
        for name in MODELS
    }

    pair_predictions = {}
    unique_pairs = {}

    # Oru source pair-ai oru murai mattum evaluate pannuvom.
    for occurrences in mixed.values():
        for item in occurrences:
            key = (
                normalize_text(item["a"]),
                normalize_text(item["b"]),
                item["label"],
                item["file"],
                item["line"],
            )

            unique_pairs[key] = item

    print(
        "\nUnique mixed-context training records:",
        len(unique_pairs),
    )

    for item in unique_pairs.values():
        key = (
            item["file"],
            item["line"],
            item["label"],
        )

        pair_predictions[key] = {}

        for name, (model, tokenizer) in models.items():
            prediction, probability = predict_probability(
                model,
                tokenizer,
                item["a"],
                item["b"],
            )

            result = {
                "file": item["file"],
                "line": item["line"],
                "expected": item["label"],
                "prediction": prediction,
                "p_same": probability,
                "correct": (
                    prediction == item["label"]
                ),
                "a": item["a"],
                "b": item["b"],
            }

            results[name].append(result)
            pair_predictions[key][name] = result

    # ---------------------------------------------------------
    # 1. SUMMARY
    # ---------------------------------------------------------

    print("\n" + "=" * 76)
    print("1. SUMMARY")
    print("=" * 76)

    for name in MODELS:
        rows = results[name]

        correct = sum(
            row["correct"]
            for row in rows
        )

        accuracy = (
            100 * correct / max(len(rows), 1)
        )

        print(
            f"{name}: {correct}/{len(rows)} correct "
            f"({accuracy:.2f}%)"
        )

        print(
            "  Expected-label counts:",
            dict(
                Counter(
                    row["expected"]
                    for row in rows
                )
            ),
        )

    # ---------------------------------------------------------
    # 2. PREDICTION CHANGES
    # ---------------------------------------------------------

    print("\n" + "=" * 76)
    print("2. V7.5 VS V7.7 PREDICTION CHANGES")
    print("=" * 76)

    changed = []

    for key, predictions in pair_predictions.items():
        old = predictions["V7.5"]
        new = predictions["V7.7"]

        if old["prediction"] != new["prediction"]:
            changed.append((key, old, new))

    print(
        "Pairs where prediction changed:",
        len(changed),
    )

    for key, old, new in changed[
        :MAX_SENTENCES_TO_SHOW
    ]:
        print(
            f"\n{key[0]}:{key[1]} "
            f"expected={key[2]}"
        )

        print(f"  A: {old['a']}")
        print(f"  B: {old['b']}")

        print(
            f"  V7.5: {old['prediction']} "
            f"P(SAME)={old['p_same']:.4f} "
            f"correct={old['correct']}"
        )

        print(
            f"  V7.7: {new['prediction']} "
            f"P(SAME)={new['p_same']:.4f} "
            f"correct={new['correct']}"
        )

    # ---------------------------------------------------------
    # 3. CONFIDENCE CHANGES
    # ---------------------------------------------------------

    print("\n" + "=" * 76)
    print("3. CONFIDENCE CHANGES")
    print("=" * 76)

    confidence_changes = []

    for key, predictions in pair_predictions.items():
        old = predictions["V7.5"]
        new = predictions["V7.7"]

        difference = abs(
            new["p_same"] - old["p_same"]
        )

        confidence_changes.append(
            (difference, key, old, new)
        )

    confidence_changes.sort(
        reverse=True,
        key=lambda item: item[0],
    )

    for difference, key, old, new in (
        confidence_changes[:20]
    ):
        print(
            f"\n|Delta P(SAME)|={difference:.4f}"
        )

        print(
            f"  {key[0]}:{key[1]} "
            f"expected={key[2]}"
        )

        print(f"  A: {old['a']}")
        print(f"  B: {old['b']}")

        print(
            f"  V7.5={old['p_same']:.4f}; "
            f"V7.7={new['p_same']:.4f}"
        )

    print("\n" + "=" * 76)
    print("DIAGNOSTIC COMPLETE")
    print(
        "Results describe these training examples only."
    )
    print(
        "They do not establish unseen-data generalization."
    )
    print("No files were changed.")
    print("=" * 76)


if __name__ == "__main__":
    main()
