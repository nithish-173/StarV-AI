from learning.dataset.semantic_dataset import SemanticDataset
from learning.dataset.semantic_tokenizer import SemanticTokenizer


def main():

    print("================================")
    print("SEMANTIC TOKENIZER TEST")
    print("================================")

    dataset = SemanticDataset()

    pairs = dataset.get_training_data()

    texts = []

    for pair in pairs:

        texts.append(
            pair["text_a"]
        )

        texts.append(
            pair["text_b"]
        )

    tokenizer = SemanticTokenizer()

    vocabulary = tokenizer.build(
        texts
    )

    print(
        "\nVocabulary size:",
        len(vocabulary)
    )

    sample = (
        "The processor executes instructions."
    )

    tokens = tokenizer.tokenize(
        sample
    )

    token_ids = tokenizer.encode(
        sample
    )

    decoded = tokenizer.decode(
        token_ids
    )

    print("\nSample:")
    print(sample)

    print("\nTokens:")
    print(tokens)

    print("\nToken IDs:")
    print(token_ids)

    print("\nDecoded:")
    print(decoded)

    print(
        "\nVocabulary file:"
    )

    print(
        tokenizer.vocabulary_file
    )


if __name__ == "__main__":
    main()