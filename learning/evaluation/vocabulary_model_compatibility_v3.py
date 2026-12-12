import json
from pathlib import Path

import torch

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
    / "semantic_transformer_paraphrase_v3.pt"
)


EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 128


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


def check_compatibility():
    print("=" * 60)
    print("V3 VOCABULARY / MODEL COMPATIBILITY CHECK")
    print("=" * 60)

    vocabulary = load_vocabulary()

    tokenizer_vocab_size = len(vocabulary)

    print(
        f"Tokenizer vocabulary : "
        f"{tokenizer_vocab_size}"
    )

    model = SemanticTransformer(
        vocab_size=tokenizer_vocab_size,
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

    model_vocab_size = (
        model.token_embedding.num_embeddings
    )

    print(
        f"Model vocabulary     : "
        f"{model_vocab_size}"
    )

    if tokenizer_vocab_size == model_vocab_size:
        print()
        print("Compatibility: PASS")
        print(
            "Vocabulary and V3 model are compatible."
        )
    else:
        print()
        print("Compatibility: FAIL")
        print(
            "Vocabulary and V3 model are incompatible."
        )

    print("=" * 60)


if __name__ == "__main__":
    check_compatibility()