from learning.dataset.vocabulary_rebuild_system import (
    VocabularyRebuildSystem
)


def main():

    system = VocabularyRebuildSystem(
        dataset_paths=[
            "learning/dataset/semantic_pairs.jsonl",
            "learning/dataset/paraphrase_pairs.jsonl"
        ]
    )

    print("================================")
    print("VOCABULARY REBUILD SYSTEM TEST")
    print("================================")

    # ------------------------------------------------------
    # 1. Load datasets
    # ------------------------------------------------------

    print("\n[1] Loading datasets...")

    texts = system.load_datasets()

    print(
        f"Texts loaded: {len(texts)}"
    )

    if not texts:
        raise AssertionError(
            "No training texts were loaded."
        )

    # ------------------------------------------------------
    # 2. Rebuild
    # ------------------------------------------------------

    print(
        "\n[2] Rebuilding vocabulary..."
    )

    vocabulary = system.rebuild()

    print(
        f"Vocabulary size: {len(vocabulary)}"
    )

    if len(vocabulary) <= 4:
        raise AssertionError(
            "Vocabulary rebuild failed. "
            "Only special tokens were created."
        )

    # ------------------------------------------------------
    # 3. Validate
    # ------------------------------------------------------

    print(
        "\n[3] Validating vocabulary..."
    )

    validation = system.validate()

    print(
        f"Valid: {validation['valid']}"
    )

    print(
        f"Vocabulary size: "
        f"{validation['vocabulary_size']}"
    )

    if not validation["valid"]:

        for error in validation["errors"]:
            print(
                f"ERROR: {error}"
            )

        raise AssertionError(
            "Vocabulary validation failed."
        )

    # ------------------------------------------------------
    # 4. Check special tokens
    # ------------------------------------------------------

    print(
        "\n[4] Checking special tokens..."
    )

    required_tokens = [
        "<PAD>",
        "<UNK>",
        "<BOS>",
        "<EOS>"
    ]

    for token in required_tokens:

        if token not in vocabulary:
            raise AssertionError(
                f"Missing special token: {token}"
            )

        print(
            f"{token}: {vocabulary[token]}"
        )

    # ------------------------------------------------------
    # 5. Check encoding
    # ------------------------------------------------------

    print(
        "\n[5] Testing token encoding..."
    )

    sample = (
        "The processor executes instructions."
    )

    encoded = system.tokenizer.encode(
        sample
    )

    print(
        f"Input: {sample}"
    )

    print(
        f"Encoded: {encoded}"
    )

    if len(encoded) < 3:
        raise AssertionError(
            "Encoding test failed."
        )

    # ------------------------------------------------------
    # 6. Check unknown-token behavior
    # ------------------------------------------------------

    print(
        "\n[6] Testing unknown-token behavior..."
    )

    unknown_text = (
        "xyzunknownword123"
    )

    unknown_encoded = (
        system.tokenizer.encode(
            unknown_text
        )
    )

    print(
        f"Input: {unknown_text}"
    )

    print(
        f"Encoded: {unknown_encoded}"
    )

    if 1 not in unknown_encoded:
        raise AssertionError(
            "Unknown token was not mapped "
            "to <UNK>."
        )

    # ------------------------------------------------------
    # 7. Save
    # ------------------------------------------------------

    print(
        "\n[7] Testing save system..."
    )

    result = system.save()

    print(
        f"Vocabulary: "
        f"{result['vocabulary_path']}"
    )

    print(
        f"Metadata: "
        f"{result['metadata_path']}"
    )

    # ------------------------------------------------------
    # COMPLETE
    # ------------------------------------------------------

    print(
        "\n================================"
    )

    print(
        "VOCABULARY REBUILD SYSTEM TEST"
    )

    print(
        "PASS"
    )

    print(
        "================================"
    )


if __name__ == "__main__":
    main()