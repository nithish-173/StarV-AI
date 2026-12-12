from knowledge.meaning_representation import MeaningRepresentation


def main():

    engine = MeaningRepresentation()

    text = "The processor executes instructions and performs calculations."

    result = engine.represent(text)

    print("================================")
    print("MEANING REPRESENTATION TEST")
    print("================================")

    print("Original:")
    print(result["original_text"])

    print()

    print("Normalized:")
    print(result["normalized_text"])

    print()

    print("Tokens:")
    print(result["tokens"])

    print()

    print("Concepts:")
    print(result["concepts"])

    print()

    print("Entities:")
    print(result["entities"])

    print()

    print("Actions:")
    print(result["actions"])

    print()

    print("Relationships:")
    print(result["relationships"])


if __name__ == "__main__":
    main()