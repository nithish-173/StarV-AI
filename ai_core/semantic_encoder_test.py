from ai_core.semantic_encoder import SemanticEncoder


def main():

    print("================================")
    print("SEMANTIC ENCODER TEST")
    print("================================")

    encoder = SemanticEncoder()

    text = (
        "The processor executes instructions "
        "and performs calculations."
    )

    vector = encoder.encode(text)

    print("\nInput:")
    print(text)

    print("\nVector:")
    print(vector)

    print("\nVector length:")
    print(len(vector))


if __name__ == "__main__":
    main()