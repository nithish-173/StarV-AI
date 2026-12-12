from learning.dataset.semantic_dataset import SemanticDataset


def main():

    print("================================")
    print("SEMANTIC DATASET CLASS TEST")
    print("================================")

    dataset = SemanticDataset()

    print(
        "\nTotal pairs:",
        len(dataset)
    )

    print(
        "\nLabel counts:",
        dataset.get_label_counts()
    )

    pairs = dataset.get_training_data()

    for index, pair in enumerate(
        pairs,
        start=1
    ):

        print(
            f"\nPair {index}:"
        )

        print(
            "A:",
            pair["text_a"]
        )

        print(
            "B:",
            pair["text_b"]
        )

        print(
            "Label:",
            pair["label"]
        )


if __name__ == "__main__":
    main()