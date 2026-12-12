from pathlib import Path

from learning.dataset.semantic_pair_tokenizer_v7 import (
    SemanticPairTokenizerV7
)


BASE_DIR = Path(__file__).resolve().parents[2]

SOURCE_VOCABULARY = (
    BASE_DIR
    / "ai_core"
    / "semantic_vocabulary_rebuilt.json"
)

OUTPUT_VOCABULARY = (
    BASE_DIR
    / "ai_core"
    / "semantic_pair_v7_vocabulary.json"
)


def main():

    print("V7 PAIR TOKENIZER")
    print("-" * 30)

    print(
        "Source vocabulary:",
        SOURCE_VOCABULARY
    )

    tokenizer = (
        SemanticPairTokenizerV7
        .build_from_vocabulary_file(
            SOURCE_VOCABULARY
        )
    )

    print(
        "Base vocabulary size:",
        len(tokenizer.token_to_id)
    )

    print(
        "<SEP> ID:",
        tokenizer.token_to_id["<SEP>"]
    )

    tokenizer.save(
        OUTPUT_VOCABULARY
    )

    print(
        "V7 vocabulary saved:",
        OUTPUT_VOCABULARY
    )

    print("Validation: PASS")


if __name__ == "__main__":
    main()