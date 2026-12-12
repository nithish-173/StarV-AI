from pathlib import Path

from learning.dataset.semantic_pair_tokenizer_v7 import (
    SemanticPairTokenizerV7
)


BASE_DIR = Path(__file__).resolve().parents[2]

VOCABULARY_PATH = (
    BASE_DIR
    / "ai_core"
    / "semantic_pair_v7_vocabulary.json"
)


def main():

    tokenizer = SemanticPairTokenizerV7.load(
        VOCABULARY_PATH
    )

    text_a = (
        "The CPU executes program instructions."
    )

    text_b = (
        "The processor carries out instructions."
    )

    result = tokenizer.encode_pair(
        text_a,
        text_b,
        max_length=32
    )

    print("V7 PAIR TOKENIZER TEST")
    print("-" * 30)

    print("Vocabulary size:")
    print(len(tokenizer.token_to_id))

    print()

    print("Text A:")
    print(text_a)

    print()

    print("Text B:")
    print(text_b)

    print()

    print("Token IDs:")
    print(result["token_ids"])

    print()

    print("Segment IDs:")
    print(result["segment_ids"])

    print()

    print("Attention mask:")
    print(result["attention_mask"])

    print()

    print("Decoded tokens:")
    print(
        tokenizer.decode(
            result["token_ids"]
        )
    )

    print()
    print("Tokenizer test: PASS")


if __name__ == "__main__":
    main()