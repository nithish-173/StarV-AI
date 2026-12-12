import json
import os
import random
import sys

import torch
import torch.nn.functional as F
from torch.optim import Adam

# Allow imports from project root
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ai_core.semantic_transformer import SemanticTransformer


# ============================================================
# Configuration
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

HARD_NEGATIVE_DATASET = os.path.join(
    PROJECT_ROOT,
    "learning",
    "dataset",
    "semantic_hard_negative_v5_pairs.jsonl",
)

VOCAB_PATH = os.path.join(
    PROJECT_ROOT,
    "ai_core",
    "semantic_vocabulary_rebuilt.json",
)

MODEL_OUTPUT = os.path.join(
    PROJECT_ROOT,
    "ai_core",
    "semantic_transformer_contrastive_v5.pt",
)

VOCAB_OUTPUT = os.path.join(
    PROJECT_ROOT,
    "ai_core",
    "semantic_transformer_contrastive_v5_vocabulary.json",
)


# ============================================================
# Training parameters
# ============================================================

SEED = 42

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 128

LEARNING_RATE = 0.0003
EPOCHS = 30

# Normal negatives use the standard margin.
NORMAL_MARGIN = 0.50

# Hard negatives must be pushed farther apart.
HARD_NEGATIVE_MARGIN = 0.75

# Extra importance for hard negatives.
HARD_NEGATIVE_WEIGHT = 2.5


# ============================================================
# Reproducibility
# ============================================================

random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# Dataset loading
# ============================================================

def load_jsonl(path, default_hard_negative=False):
    data = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                )

            if "text_a" not in item:
                raise ValueError(
                    f"Missing text_a in {path}, line {line_number}"
                )

            if "text_b" not in item:
                raise ValueError(
                    f"Missing text_b in {path}, line {line_number}"
                )

            if "label" not in item:
                raise ValueError(
                    f"Missing label in {path}, line {line_number}"
                )

            label = int(item["label"])

            if label not in (0, 1):
                raise ValueError(
                    f"Invalid label in {path}, line {line_number}: {label}"
                )

            data.append(
                {
                    "text_a": item["text_a"],
                    "text_b": item["text_b"],
                    "label": label,
                    "hard_negative": bool(
                        item.get(
                            "hard_negative",
                            default_hard_negative
                        )
                    ),
                }
            )

    return data


def load_all_training_data():
    semantic = load_jsonl(SEMANTIC_DATASET)
    paraphrase = load_jsonl(PARAPHRASE_DATASET)
    targeted = load_jsonl(TARGETED_DATASET)
    hard_negative = load_jsonl(
        HARD_NEGATIVE_DATASET,
        default_hard_negative=True,
    )

    combined = (
        semantic
        + paraphrase
        + targeted
        + hard_negative
    )

    print("Dataset statistics")
    print("------------------")
    print(f"Semantic pairs       : {len(semantic)}")
    print(f"Paraphrase pairs     : {len(paraphrase)}")
    print(f"Targeted V3 pairs    : {len(targeted)}")
    print(f"Hard-negative pairs  : {len(hard_negative)}")
    print(f"Total training pairs : {len(combined)}")

    positive_count = sum(
        1 for item in combined if item["label"] == 1
    )

    negative_count = sum(
        1 for item in combined if item["label"] == 0
    )

    hard_negative_count = sum(
        1
        for item in combined
        if item["hard_negative"]
    )

    print(f"SAME pairs           : {positive_count}")
    print(f"DIFFERENT pairs      : {negative_count}")
    print(f"Hard negatives       : {hard_negative_count}")
    print()

    return combined


# ============================================================
# Vocabulary
# ============================================================

def load_vocabulary():
    with open(VOCAB_PATH, "r", encoding="utf-8") as file:
        vocab_data = json.load(file)

    vocabulary = vocab_data["vocabulary"]

    return vocabulary, vocab_data


# ============================================================
# Tokenization
# ============================================================

def normalize_text(text):
    return text.lower().strip()


def tokenize(text):
    text = normalize_text(text)

    # Keep punctuation separated.
    punctuation = [
        ".", ",", "!", "?", ";", ":",
        "(", ")", "[", "]", "{", "}",
        "-", "_", "/"
    ]

    for symbol in punctuation:
        text = text.replace(symbol, f" {symbol} ")

    return text.split()


def encode_text(text, vocabulary):
    tokens = tokenize(text)

    unk_id = vocabulary["<UNK>"]
    bos_id = vocabulary["<BOS>"]
    eos_id = vocabulary["<EOS>"]

    token_ids = [bos_id]

    for token in tokens:
        token_ids.append(
            vocabulary.get(token, unk_id)
        )

    token_ids.append(eos_id)

    # Limit sequence length.
    token_ids = token_ids[:MAX_SEQUENCE_LENGTH]

    return token_ids


def pad_sequence(token_ids, pad_id):
    if len(token_ids) < MAX_SEQUENCE_LENGTH:
        token_ids = token_ids + [
            pad_id
        ] * (
            MAX_SEQUENCE_LENGTH - len(token_ids)
        )

    return token_ids[:MAX_SEQUENCE_LENGTH]


# ============================================================
# Batch preparation
# ============================================================

def prepare_batch(dataset, vocabulary):
    pad_id = vocabulary["<PAD>"]

    a_batch = []
    b_batch = []
    labels = []
    hard_flags = []

    for item in dataset:
        a_ids = encode_text(
            item["text_a"],
            vocabulary,
        )

        b_ids = encode_text(
            item["text_b"],
            vocabulary,
        )

        a_batch.append(
            pad_sequence(a_ids, pad_id)
        )

        b_batch.append(
            pad_sequence(b_ids, pad_id)
        )

        labels.append(item["label"])
        hard_flags.append(
            item["hard_negative"]
        )

    return (
        torch.tensor(
            a_batch,
            dtype=torch.long,
        ),
        torch.tensor(
            b_batch,
            dtype=torch.long,
        ),
        torch.tensor(
            labels,
            dtype=torch.float32,
        ),
        torch.tensor(
            hard_flags,
            dtype=torch.bool,
        ),
    )


# ============================================================
# Weighted contrastive loss
# ============================================================

def weighted_contrastive_loss(
    embedding_a,
    embedding_b,
    labels,
    hard_flags,
):
    similarity = F.cosine_similarity(
        embedding_a,
        embedding_b,
        dim=1,
    )

    distance = 1.0 - similarity

    # --------------------------------------------------------
    # SAME pairs
    #
    # Pull embeddings together.
    # Target distance = 0.
    # --------------------------------------------------------

    positive_loss = distance.pow(2)

    # --------------------------------------------------------
    # DIFFERENT pairs
    #
    # Push embeddings apart.
    #
    # Normal negative:
    #   margin = 0.50
    #
    # Hard negative:
    #   margin = 0.75
    #   weight = 2.5
    # --------------------------------------------------------

    negative_margin = torch.where(
        hard_flags,
        torch.full_like(
            distance,
            HARD_NEGATIVE_MARGIN,
        ),
        torch.full_like(
            distance,
            NORMAL_MARGIN,
        ),
    )

    negative_loss = torch.clamp(
        negative_margin - distance,
        min=0.0,
    ).pow(2)

    negative_weight = torch.where(
        hard_flags,
        torch.full_like(
            distance,
            HARD_NEGATIVE_WEIGHT,
        ),
        torch.ones_like(distance),
    )

    negative_loss = (
        negative_loss * negative_weight
    )

    # --------------------------------------------------------
    # Select positive or negative loss.
    # --------------------------------------------------------

    loss = torch.where(
        labels > 0.5,
        positive_loss,
        negative_loss,
    )

    return loss.mean(), similarity.detach()


# ============================================================
# Main training
# ============================================================

def main():
    print("==========================================")
    print("V5 HARD-NEGATIVE CONTRASTIVE TRAINING")
    print("==========================================")
    print()

    # --------------------------------------------------------
    # Load vocabulary
    # --------------------------------------------------------

    vocabulary, vocabulary_data = load_vocabulary()

    vocab_size = len(vocabulary)

    print(f"Vocabulary size : {vocab_size}")
    print()

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    dataset = load_all_training_data()

    # --------------------------------------------------------
    # Prepare tensors
    # --------------------------------------------------------

    input_a, input_b, labels, hard_flags = (
        prepare_batch(
            dataset,
            vocabulary,
        )
    )

    # --------------------------------------------------------
    # Create model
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

    print("Training configuration")
    print("----------------------")
    print(f"Embedding dimension : {EMBEDDING_DIM}")
    print(f"Attention heads     : {NUM_HEADS}")
    print(f"Transformer layers  : {NUM_LAYERS}")
    print(f"Feedforward dim     : {FEEDFORWARD_DIM}")
    print(f"Learning rate       : {LEARNING_RATE}")
    print(f"Epochs              : {EPOCHS}")
    print(f"Normal margin       : {NORMAL_MARGIN}")
    print(f"Hard margin         : {HARD_NEGATIVE_MARGIN}")
    print(f"Hard weight         : {HARD_NEGATIVE_WEIGHT}")
    print()

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad()

        embedding_a = model(input_a)
        embedding_b = model(input_b)

        loss, similarities = (
            weighted_contrastive_loss(
                embedding_a,
                embedding_b,
                labels,
                hard_flags,
            )
        )

        loss.backward()

        optimizer.step()

        with torch.no_grad():
            same_mask = labels == 1
            different_mask = labels == 0
            hard_mask = hard_flags

            same_similarity = (
                similarities[same_mask].mean().item()
                if same_mask.any()
                else 0.0
            )

            different_similarity = (
                similarities[different_mask].mean().item()
                if different_mask.any()
                else 0.0
            )

            hard_similarity = (
                similarities[hard_mask].mean().item()
                if hard_mask.any()
                else 0.0
            )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} - "
            f"Loss: {loss.item():.6f} - "
            f"SAME: {same_similarity:.4f} - "
            f"DIFFERENT: {different_similarity:.4f} - "
            f"HARD: {hard_similarity:.4f}"
        )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    torch.save(
        model.state_dict(),
        MODEL_OUTPUT,
    )

    # Save the exact vocabulary used.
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
    print("==========================================")
    print("V5 TRAINING COMPLETE")
    print("==========================================")
    print()
    print(f"Model saved : {MODEL_OUTPUT}")
    print(f"Vocab saved : {VOCAB_OUTPUT}")
    print()


if __name__ == "__main__":
    main()