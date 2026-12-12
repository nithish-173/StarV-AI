from learning.evaluation.vocabulary_model_compatibility import (
    VocabularyModelCompatibility
)


def main():

    checker = VocabularyModelCompatibility(
        vocabulary_path=(
            "ai_core/"
            "semantic_vocabulary_rebuilt.json"
        ),
        model_path=(
            "ai_core/"
            "semantic_transformer_paraphrase.pt"
        )
    )

    result = checker.report()

    if not result["compatible"]:
        raise AssertionError(
            "Vocabulary-model compatibility test failed."
        )

    if result["tokenizer_vocab_size"] != 123:
        raise AssertionError(
            "Unexpected tokenizer vocabulary size."
        )

    if result["model_vocab_size"] != 123:
        raise AssertionError(
            "Unexpected model vocabulary size."
        )

    print(
        "\nVOCABULARY-MODEL COMPATIBILITY TEST: PASS"
    )


if __name__ == "__main__":
    main()