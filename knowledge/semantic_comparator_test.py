from knowledge.semantic_comparator import SemanticComparator


def main():

    comparator = SemanticComparator()

    text_a = "The processor executes instructions and performs calculations."

    text_b = "The CPU runs program instructions and carries out computations."

    text_c = "A keyboard is an input device used to enter information."


    result_ab = comparator.compare(
        text_a,
        text_b
    )

    result_ac = comparator.compare(
        text_a,
        text_c
    )


    print("================================")
    print("SEMANTIC COMPARATOR TEST")
    print("================================")

    print()
    print("Test 1")
    print("A:", text_a)
    print("B:", text_b)
    print("Result:", result_ab)

    print()
    print("Test 2")
    print("A:", text_a)
    print("C:", text_c)
    print("Result:", result_ac)


if __name__ == "__main__":
    main()