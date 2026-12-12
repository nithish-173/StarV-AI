import json
import os
import sys

import torch
import torch.nn.functional as F


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from ai_core.semantic_transformer import SemanticTransformer


# ============================================================
# Paths
# ============================================================

DATASET_PATH = os.path.join(
    PROJECT_ROOT,
    "learning",
    "dataset",
    "unseen_paraphrase_pairs.jsonl",
)

VOCAB_PATH = os.path.join(
    PROJECT_ROOT,
    "ai_core",
    "semantic_vocabulary_rebuilt.json",
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "ai_core",
    "semantic_transformer_relation_v6.pt",
)


# ============================================================
# Model configuration
# ============================================================

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 128

THRESHOLD = 0.5


# ============================================================
# Dataset
# ============================================================

def load_dataset():
    pairs = []

    with open(
        DATASET_PATH,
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
                item = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line "
                    f"{line_number}: {exc}"
                )

            pairs.append(item)

    return pairs


# ============================================================
# Vocabulary
# ============================================================

def load_vocabulary():
    with open(
        VOCAB_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    return data["vocabulary"]


# ============================================================
# Tokenization
# ============================================================

def normalize_text(text):
    return text.lower().strip()


def tokenize(text):
    text = normalize_text(text)

    punctuation = [
        ".", ",", "!", "?", ";", ":",
        "(", ")", "[", "]", "{", "}",
        "-", "_", "/"
    ]

    for symbol in punctuation:
        text = text.replace(
            symbol,
            f" {symbol} "
        )

    return text.split()


def encode_text(text, vocabulary):
    tokens = tokenize(text)

    bos_id = vocabulary["<BOS>"]
    eos_id = vocabulary["<EOS>"]
    unk_id = vocabulary["<UNK>"]

    token_ids = [bos_id]

    for token in tokens:
        token_ids.append(
            vocabulary.get(
                token,
                unk_id,
            )
        )

    token_ids.append(eos_id)

    return token_ids[:MAX_SEQUENCE_LENGTH]


def pad_sequence(
    token_ids,
    pad_id,
):
    if len(token_ids) < MAX_SEQUENCE_LENGTH:

        token_ids = token_ids + [
            pad_id
        ] * (
            MAX_SEQUENCE_LENGTH
            - len(token_ids)
        )

    return token_ids[:MAX_SEQUENCE_LENGTH]


# ============================================================
# Model
# ============================================================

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
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint
    )

    model.eval()

    return model


# ============================================================
# Similarity
# ============================================================

def calculate_similarity(
    model,
    text_a,
    text_b,
    vocabulary,
):
    pad_id = vocabulary["<PAD>"]

    ids_a = encode_text(
        text_a,
        vocabulary,
    )

    ids_b = encode_text(
        text_b,
        vocabulary,
    )

    ids_a = pad_sequence(
        ids_a,
        pad_id,
    )

    ids_b = pad_sequence(
        ids_b,
        pad_id,
    )

    input_a = torch.tensor(
        [ids_a],
        dtype=torch.long,
    )

    input_b = torch.tensor(
        [ids_b],
        dtype=torch.long,
    )

    with torch.no_grad():

        embedding_a = model(
            input_a
        )

        embedding_b = model(
            input_b
        )

        similarity = (
            F.cosine_similarity(
                embedding_a,
                embedding_b,
                dim=1,
            ).item()
        )

    return similarity


# ============================================================
# Main benchmark
# ============================================================

def main():

    print(
        "=========================================="
    )

    print(
        "V6 UNSEEN PARAPHRASE BENCHMARK"
    )

    print(
        "=========================================="
    )

    print()

    vocabulary = load_vocabulary()

    model = load_model(
        len(vocabulary)
    )

    pairs = load_dataset()

    total = len(pairs)

    same_total = sum(
        1
        for pair in pairs
        if int(pair["label"]) == 1
    )

    different_total = sum(
        1
        for pair in pairs
        if int(pair["label"]) == 0
    )

    correct = 0
    same_correct = 0
    different_correct = 0

    failures = []

    print(
        f"Total pairs      : {total}"
    )

    print(
        f"SAME pairs       : {same_total}"
    )

    print(
        f"DIFFERENT pairs  : {different_total}"
    )

    print(
        f"Threshold        : {THRESHOLD}"
    )

    print()

    print(
        "------------------------------------------"
    )

    for index, pair in enumerate(
        pairs,
        start=1,
    ):

        text_a = pair["text_a"]
        text_b = pair["text_b"]
        label = int(pair["label"])

        similarity = calculate_similarity(
            model,
            text_a,
            text_b,
            vocabulary,
        )

        predicted_label = (
            1
            if similarity >= THRESHOLD
            else 0
        )

        is_correct = (
            predicted_label == label
        )

        if is_correct:

            correct += 1

            if label == 1:
                same_correct += 1
            else:
                different_correct += 1

        else:

            failures.append(
                {
                    "pair": index,
                    "label": label,
                    "similarity": similarity,
                    "text_a": text_a,
                    "text_b": text_b,
                }
            )

        status = (
            "PASS"
            if is_correct
            else "FAIL"
        )

        label_name = (
            "SAME"
            if label == 1
            else "DIFFERENT"
        )

        print(
            f"Pair {index:02d} "
            f"{label_name:9s} "
            f"{similarity: .4f} "
            f"{status}"
        )

    # ========================================================
    # Metrics
    # ========================================================

    accuracy = (
        correct / total * 100
        if total
        else 0.0
    )

    same_accuracy = (
        same_correct / same_total * 100
        if same_total
        else 0.0
    )

    different_accuracy = (
        different_correct
        / different_total
        * 100
        if different_total
        else 0.0
    )

    print()

    print(
        "=========================================="
    )

    print(
        "V6 BENCHMARK RESULTS"
    )

    print(
        "=========================================="
    )

    print(
        f"Total pairs       : {total}"
    )

    print(
        f"SAME pairs        : {same_total}"
    )

    print(
        f"DIFFERENT pairs   : {different_total}"
    )

    print(
        f"Correct           : {correct}"
    )

    print(
        f"Incorrect         : {total - correct}"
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

    print(
        f"Threshold         : {THRESHOLD}"
    )

    print()

    # ========================================================
    # Failure report
    # ========================================================

    if failures:

        print("FAILED PAIRS")
        print("------------")

        for failure in failures:

            expected = (
                "SAME"
                if failure["label"] == 1
                else "DIFFERENT"
            )

            print()

            print(
                f"Pair {failure['pair']:02d}"
            )

            print(
                f"Expected    : {expected}"
            )

            print(
                f"Similarity  : "
                f"{failure['similarity']:.4f}"
            )

            print(
                f"Text A      : "
                f"{failure['text_a']}"
            )

            print(
                f"Text B      : "
                f"{failure['text_b']}"
            )

    else:

        print(
            "No benchmark failures."
        )

    print()

    # ========================================================
    # Final classification
    # ========================================================

    if accuracy >= 90.0:

        print(
            "V6 UNSEEN PARAPHRASE "
            "GENERALIZATION: STRONG"
        )

    elif accuracy > 76.67:

        print(
            "V6 UNSEEN PARAPHRASE "
            "GENERALIZATION: IMPROVED"
        )

    else:

        print(
            "V6 UNSEEN PARAPHRASE "
            "GENERALIZATION: NEEDS IMPROVEMENT"
        )


if __name__ == "__main__":
    main()