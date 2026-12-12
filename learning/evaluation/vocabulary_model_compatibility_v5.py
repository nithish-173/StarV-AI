import json
import os
import sys

import torch


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


VOCAB_PATH = os.path.join(
    PROJECT_ROOT,
    "ai_core",
    "semantic_vocabulary_rebuilt.json",
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "ai_core",
    "semantic_transformer_contrastive_v5.pt",
)


def load_vocabulary():
    with open(
        VOCAB_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    return data["vocabulary"]


def check_model_vocabulary(vocabulary):
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    token_embedding_weight = checkpoint.get(
        "token_embedding.weight"
    )

    if token_embedding_weight is None:
        print(
            "Compatibility: FAIL"
        )
        print(
            "Could not find token_embedding.weight "
            "in the V5 model checkpoint."
        )
        return False

    model_vocab_size = (
        token_embedding_weight.shape[0]
    )

    tokenizer_vocab_size = len(vocabulary)

    print(
        f"Tokenizer vocabulary : "
        f"{tokenizer_vocab_size}"
    )

    print(
        f"Model vocabulary     : "
        f"{model_vocab_size}"
    )

    print()

    if tokenizer_vocab_size != model_vocab_size:
        print("Compatibility: FAIL")
        print(
            "Vocabulary size mismatch: "
            f"tokenizer={tokenizer_vocab_size}, "
            f"model={model_vocab_size}"
        )
        return False

    print("Compatibility: PASS")
    print(
        "Vocabulary and V5 model are compatible."
    )

    return True


def main():
    print(
        "=========================================="
    )
    print(
        "V5 VOCABULARY / MODEL COMPATIBILITY"
    )
    print(
        "=========================================="
    )
    print()

    vocabulary = load_vocabulary()

    check_model_vocabulary(
        vocabulary
    )


if __name__ == "__main__":
    main()