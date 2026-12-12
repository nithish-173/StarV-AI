import json
import os
import random
import sys

import torch
import torch.nn.functional as F
from torch.optim import Adam


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from ai_core.semantic_transformer import SemanticTransformer


# ============================================================
# Dataset paths
# ============================================================

SEMANTIC_DATASET = os.path.join(
    PROJECT_ROOT,
    "learning",
    "dataset",
    "semantic_pairs.jsonl",
)

PARAPHRASE_DATASET = os.path.join(
    PROJECT_ROOT,
    "learning",
    "dataset",
    "paraphrase_pairs.jsonl",
)

TARGETED_DATASET = os.path.join(
    PROJECT_ROOT,
    "learning",
    "dataset",
    "semantic_targeted_v3_pairs.jsonl",
)

RELATION_DATASET = os.path.join(
    PROJECT_ROOT,
    "learning",
    "dataset",
    "semantic_relation_representations_v6.jsonl",
)

VOCAB_PATH = os.path.join(
    PROJECT_ROOT,
    "ai_core",
    "semantic_vocabulary_rebuilt.json",
)

MODEL_OUTPUT = os.path.join(
    PROJECT_ROOT,
    "ai_core",
    "semantic_transformer_relation_v6.pt",
)

VOCAB_OUTPUT = os.path.join(
    PROJECT_ROOT,
    "ai_core",
    "semantic_transformer_relation_v6_vocabulary.json",
)


# ============================================================
# Configuration
# ============================================================

SEED = 42

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 128

LEARNING_RATE = 0.0002
EPOCHS = 30

NORMAL_MARGIN = 0.50

# Relation examples receive additional importance.
RELATION_WEIGHT = 2.0


# ============================================================
# Reproducibility
# ============================================================

random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# JSONL loader
# ============================================================

def load_jsonl(path):
    records = []

    with open(
        path,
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
                    f"Invalid JSON in {path}, "
                    f"line {line_number}: {exc}"
                )

            records.append(item)

    return records


# ============================================================
# Load vocabulary
# ============================================================

def load_vocabulary():
    with open(
        VOCAB_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    return data["vocabulary"], data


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
# Load normal semantic / paraphrase datasets
# ============================================================

def prepare_normal_pairs():
    semantic = load_jsonl(
        SEMANTIC_DATASET
    )

    paraphrase = load_jsonl(
        PARAPHRASE_DATASET
    )

    targeted = load_jsonl(
        TARGETED_DATASET
    )

    pairs = []

    for item in (
        semantic
        + paraphrase
        + targeted
    ):

        pairs.append(
            {
                "text_a": item["text_a"],
                "text_b": item["text_b"],
                "label": int(item["label"]),
                "weight": 1.0,
                "source": "normal",
            }
        )

    return pairs


# ============================================================
# Prepare relation pairs
# ============================================================

def prepare_relation_pairs():
    records = load_jsonl(
        RELATION_DATASET
    )

    relation_pairs = []

    for item in records:

        text = item["text"]

        representation = item[
            "representation"
        ]

        relation_pairs.append(
            {
                "text_a": text,
                "text_b": representation,
                "label": 1,
                "weight": RELATION_WEIGHT,
                "source": "relation",
            }
        )

    return relation_pairs


# ============================================================
# Prepare complete dataset
# ============================================================

def prepare_dataset():

    normal_pairs = (
        prepare_normal_pairs()
    )

    relation_pairs = (
        prepare_relation_pairs()
    )

    dataset = (
        normal_pairs
        + relation_pairs
    )

    print("Dataset statistics")
    print("------------------")

    print(
        f"Normal pairs       : "
        f"{len(normal_pairs)}"
    )

    print(
        f"Relation pairs     : "
        f"{len(relation_pairs)}"
    )

    print(
        f"Total pairs        : "
        f"{len(dataset)}"
    )

    normal_same = sum(
        1
        for item in normal_pairs
        if item["label"] == 1
    )

    normal_different = sum(
        1
        for item in normal_pairs
        if item["label"] == 0
    )

    print(
        f"Normal SAME        : "
        f"{normal_same}"
    )

    print(
        f"Normal DIFFERENT   : "
        f"{normal_different}"
    )

    print(
        f"Relation weight    : "
        f"{RELATION_WEIGHT}"
    )

    print()

    return dataset


# ============================================================
# Tensor preparation
# ============================================================

def prepare_tensors(
    dataset,
    vocabulary,
):
    pad_id = vocabulary["<PAD>"]

    batch_a = []
    batch_b = []
    labels = []
    weights = []

    for item in dataset:

        ids_a = encode_text(
            item["text_a"],
            vocabulary,
        )

        ids_b = encode_text(
            item["text_b"],
            vocabulary,
        )

        batch_a.append(
            pad_sequence(
                ids_a,
                pad_id,
            )
        )

        batch_b.append(
            pad_sequence(
                ids_b,
                pad_id,
            )
        )

        labels.append(
            item["label"]
        )

        weights.append(
            item["weight"]
        )

    return (
        torch.tensor(
            batch_a,
            dtype=torch.long,
        ),
        torch.tensor(
            batch_b,
            dtype=torch.long,
        ),
        torch.tensor(
            labels,
            dtype=torch.float32,
        ),
        torch.tensor(
            weights,
            dtype=torch.float32,
        ),
    )


# ============================================================
# Relation-aware contrastive loss
# ============================================================

def relation_aware_loss(
    embedding_a,
    embedding_b,
    labels,
    weights,
):
    similarity = F.cosine_similarity(
        embedding_a,
        embedding_b,
        dim=1,
    )

    distance = 1.0 - similarity

    # --------------------------------------------------------
    # SAME
    #
    # Pull semantic representations together.
    # --------------------------------------------------------

    positive_loss = distance.pow(2)

    # --------------------------------------------------------
    # DIFFERENT
    #
    # Push unrelated meanings apart.
    # --------------------------------------------------------

    negative_loss = torch.clamp(
        NORMAL_MARGIN - distance,
        min=0.0,
    ).pow(2)

    pair_loss = torch.where(
        labels > 0.5,
        positive_loss,
        negative_loss,
    )

    # Relation pairs receive higher importance.
    weighted_loss = (
        pair_loss * weights
    )

    return (
        weighted_loss.mean(),
        similarity.detach(),
    )


# ============================================================
# Main
# ============================================================

def main():

    print(
        "=========================================="
    )

    print(
        "V6 SEMANTIC RELATION-AWARE TRAINING"
    )

    print(
        "=========================================="
    )

    print()

    # --------------------------------------------------------
    # Vocabulary
    # --------------------------------------------------------

    vocabulary, vocabulary_data = (
        load_vocabulary()
    )

    vocab_size = len(vocabulary)

    print(
        f"Vocabulary size : {vocab_size}"
    )

    print()

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = prepare_dataset()

    (
        input_a,
        input_b,
        labels,
        weights,
    ) = prepare_tensors(
        dataset,
        vocabulary,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = SemanticTransformer(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=0.1,
    )

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    model.train()

    print(
        "Training configuration"
    )

    print(
        "----------------------"
    )

    print(
        f"Embedding dimension : "
        f"{EMBEDDING_DIM}"
    )

    print(
        f"Attention heads     : "
        f"{NUM_HEADS}"
    )

    print(
        f"Transformer layers  : "
        f"{NUM_LAYERS}"
    )

    print(
        f"Feedforward dim     : "
        f"{FEEDFORWARD_DIM}"
    )

    print(
        f"Learning rate       : "
        f"{LEARNING_RATE}"
    )

    print(
        f"Epochs              : "
        f"{EPOCHS}"
    )

    print(
        f"Normal margin       : "
        f"{NORMAL_MARGIN}"
    )

    print(
        f"Relation weight     : "
        f"{RELATION_WEIGHT}"
    )

    print()

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        optimizer.zero_grad()

        embedding_a = model(
            input_a
        )

        embedding_b = model(
            input_b
        )

        loss, similarities = (
            relation_aware_loss(
                embedding_a,
                embedding_b,
                labels,
                weights,
            )
        )

        loss.backward()

        optimizer.step()

        with torch.no_grad():

            same_mask = labels == 1
            different_mask = labels == 0

            same_similarity = (
                similarities[
                    same_mask
                ].mean().item()
                if same_mask.any()
                else 0.0
            )

            different_similarity = (
                similarities[
                    different_mask
                ].mean().item()
                if different_mask.any()
                else 0.0
            )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} - "
            f"Loss: {loss.item():.6f} - "
            f"SAME: {same_similarity:.4f} - "
            f"DIFFERENT: "
            f"{different_similarity:.4f}"
        )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    torch.save(
        model.state_dict(),
        MODEL_OUTPUT,
    )

    with open(
        VOCAB_OUTPUT,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            vocabulary_data,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()

    print(
        "=========================================="
    )

    print(
        "V6 TRAINING COMPLETE"
    )

    print(
        "=========================================="
    )

    print()

    print(
        f"Model saved : {MODEL_OUTPUT}"
    )

    print(
        f"Vocab saved : {VOCAB_OUTPUT}"
    )

    print()


if __name__ == "__main__":
    main()