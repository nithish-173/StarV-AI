import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from ai_core.semantic_transformer import SemanticTransformer


BASE_DIR = Path(__file__).resolve().parents[2]

VOCAB_PATH = (
    BASE_DIR
    / "ai_core"
    / "semantic_vocabulary_rebuilt.json"
)

MODEL_PATH = (
    BASE_DIR
    / "ai_core"
    / "semantic_transformer_contrastive_v4.pt"
)

DATASET_PATH = (
    BASE_DIR
    / "learning"
    / "dataset"
    / "unseen_paraphrase_pairs.jsonl"
)


EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 128

THRESHOLD = 0.5


def load_vocabulary():
    with open(
        VOCAB_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    if "vocabulary" not in data:
        raise ValueError(
            "Invalid vocabulary file: "
            "missing 'vocabulary'."
        )

    return data["vocabulary"]


def load_dataset():
    pairs = []

    with open(
        DATASET_PATH,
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

            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON at line "
                    f"{line_number}: {e}"
                )

            if (
                "text_a" not in item
                or "text_b" not in item
                or "label" not in item
            ):
                raise ValueError(
                    f"Invalid pair at line "
                    f"{line_number}"
                )

            label = int(item["label"])

            if label not in (0, 1):
                raise ValueError(
                    f"Invalid label at line "
                    f"{line_number}: {label}"
                )

            pairs.append(
                {
                    "text_a": item["text_a"],
                    "text_b": item["text_b"],
                    "label": label,
                }
            )

    return pairs


def build_encoder(vocabulary):
    pad_id = vocabulary["<PAD>"]
    unk_id = vocabulary["<UNK>"]
    bos_id = vocabulary["<BOS>"]
    eos_id = vocabulary["<EOS>"]

    def encode(text):
        text = text.lower().strip()

        tokens = re.findall(
            r"[a-z0-9]+|[^\w\s]",
            text,
            re.UNICODE,
        )

        token_ids = [
            vocabulary.get(
                token,
                unk_id,
            )
            for token in tokens
        ]

        token_ids = token_ids[
            :MAX_SEQUENCE_LENGTH - 2
        ]

        token_ids = (
            [bos_id]
            + token_ids
            + [eos_id]
        )

        if len(token_ids) < MAX_SEQUENCE_LENGTH:
            token_ids += [
                pad_id
            ] * (
                MAX_SEQUENCE_LENGTH
                - len(token_ids)
            )

        return token_ids

    return encode


def load_model(vocab_size):
    model = SemanticTransformer(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=0.1,
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
    )

    model.load_state_dict(checkpoint)

    model.eval()

    return model


def similarity_score(
    model,
    encode,
    text_a,
    text_b,
):
    input_a = torch.tensor(
        [encode(text_a)],
        dtype=torch.long,
    )

    input_b = torch.tensor(
        [encode(text_b)],
        dtype=torch.long,
    )

    with torch.no_grad():
        embedding_a = model(input_a)
        embedding_b = model(input_b)

        embedding_a = F.normalize(
            embedding_a,
            p=2,
            dim=1,
        )

        embedding_b = F.normalize(
            embedding_b,
            p=2,
            dim=1,
        )

        similarity = torch.sum(
            embedding_a * embedding_b,
            dim=1,
        ).item()

    return similarity


def run_benchmark():
    print("=" * 60)
    print("V4 UNSEEN PARAPHRASE BENCHMARK")
    print("=" * 60)

    vocabulary = load_vocabulary()
    pairs = load_dataset()

    model = load_model(
        len(vocabulary)
    )

    encode = build_encoder(
        vocabulary
    )

    print(
        f"Vocabulary size : "
        f"{len(vocabulary)}"
    )

    print(
        f"Total pairs     : "
        f"{len(pairs)}"
    )

    same_total = sum(
        1
        for pair in pairs
        if pair["label"] == 1
    )

    different_total = sum(
        1
        for pair in pairs
        if pair["label"] == 0
    )

    print(
        f"SAME pairs      : "
        f"{same_total}"
    )

    print(
        f"DIFFERENT pairs : "
        f"{different_total}"
    )

    print(
        f"Threshold       : "
        f"{THRESHOLD}"
    )

    print()
    print("-" * 60)
    print("PAIR RESULTS")
    print("-" * 60)

    correct = 0
    same_correct = 0
    different_correct = 0

    failures = []

    for index, pair in enumerate(
        pairs,
        start=1,
    ):
        score = similarity_score(
            model,
            encode,
            pair["text_a"],
            pair["text_b"],
        )

        predicted_label = (
            1
            if score >= THRESHOLD
            else 0
        )

        expected_label = pair["label"]

        is_correct = (
            predicted_label
            == expected_label
        )

        if is_correct:
            correct += 1

            if expected_label == 1:
                same_correct += 1
            else:
                different_correct += 1
        else:
            failures.append(
                {
                    "pair": index,
                    "expected": expected_label,
                    "predicted": predicted_label,
                    "similarity": score,
                    "text_a": pair["text_a"],
                    "text_b": pair["text_b"],
                }
            )

        status = (
            "PASS"
            if is_correct
            else "FAIL"
        )

        print(
            f"Pair {index:02d} | "
            f"Expected={expected_label} | "
            f"Predicted={predicted_label} | "
            f"Similarity={score:.4f} | "
            f"{status}"
        )

    total = len(pairs)

    accuracy = (
        correct / total * 100
        if total
        else 0
    )

    same_accuracy = (
        same_correct / same_total * 100
        if same_total
        else 0
    )

    different_accuracy = (
        different_correct
        / different_total
        * 100
        if different_total
        else 0
    )

    print()
    print("=" * 60)
    print("V4 BENCHMARK SUMMARY")
    print("=" * 60)

    print(
        f"Total pairs       : "
        f"{total}"
    )

    print(
        f"SAME pairs        : "
        f"{same_total}"
    )

    print(
        f"DIFFERENT pairs   : "
        f"{different_total}"
    )

    print(
        f"Correct           : "
        f"{correct}"
    )

    print(
        f"Incorrect         : "
        f"{total - correct}"
    )

    print(
        f"Overall accuracy  : "
        f"{accuracy:.2f}%"
    )

    print(
        f"SAME accuracy     : "
        f"{same_accuracy:.2f}%"
    )

    print(
        f"DIFFERENT accuracy: "
        f"{different_accuracy:.2f}%"
    )

    if failures:
        print()
        print("-" * 60)
        print("FAILED PAIRS")
        print("-" * 60)

        for failure in failures:
            print(
                f"\nPair {failure['pair']}"
            )

            print(
                f"Expected   : "
                f"{failure['expected']}"
            )

            print(
                f"Predicted  : "
                f"{failure['predicted']}"
            )

            print(
                f"Similarity : "
                f"{failure['similarity']:.4f}"
            )

            print(
                f"A: {failure['text_a']}"
            )

            print(
                f"B: {failure['text_b']}"
            )

    print()
    print("=" * 60)

    if accuracy >= 90:
        print(
            "V4 UNSEEN PARAPHRASE "
            "GENERALIZATION: EXCELLENT"
        )
    elif accuracy >= 80:
        print(
            "V4 UNSEEN PARAPHRASE "
            "GENERALIZATION: GOOD"
        )
    else:
        print(
            "V4 UNSEEN PARAPHRASE "
            "GENERALIZATION: NEEDS IMPROVEMENT"
        )

    print("=" * 60)


if __name__ == "__main__":
    run_benchmark()