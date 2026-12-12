from learning.dataset.semantic_dataset_manager import (
    SemanticDatasetManager
)


def main():

    print("================================")
    print("SEMANTIC DATASET EXPANSION")
    print("================================")

    manager = SemanticDatasetManager()

    new_pairs = [

        # =====================================================
        # COMPUTER / CPU
        # =====================================================

        (
            "The CPU executes program instructions.",
            "The processor carries out instructions for programs.",
            1
        ),

        (
            "The processor performs computations.",
            "The CPU carries out calculations.",
            1
        ),

        (
            "The CPU executes instructions.",
            "A keyboard enters information into a computer.",
            0
        ),

        # =====================================================
        # RAM / MEMORY
        # =====================================================

        (
            "RAM temporarily holds data for active programs.",
            "Computer memory keeps information available while applications run.",
            1
        ),

        (
            "Memory stores data temporarily while software is running.",
            "RAM provides temporary storage for running applications.",
            1
        ),

        (
            "RAM temporarily stores data.",
            "A monitor displays visual information.",
            0
        ),

        # =====================================================
        # OPERATING SYSTEM
        # =====================================================

        (
            "An operating system manages computer hardware.",
            "System software controls hardware resources.",
            1
        ),

        (
            "The OS manages system resources.",
            "An operating system coordinates computer resources.",
            1
        ),

        (
            "The operating system manages hardware.",
            "A printer produces physical documents.",
            0
        ),

        # =====================================================
        # INPUT / OUTPUT
        # =====================================================

        (
            "A keyboard is used to enter information.",
            "A keyboard allows users to input information.",
            1
        ),

        (
            "A monitor displays visual output.",
            "A display shows information to the user.",
            1
        ),

        (
            "A keyboard is an input device.",
            "A monitor is an output device.",
            0
        ),

        # =====================================================
        # STORAGE
        # =====================================================

        (
            "An SSD stores data persistently.",
            "A solid state drive provides permanent data storage.",
            1
        ),

        (
            "A hard disk stores files for long-term use.",
            "An HDD provides persistent storage for data.",
            1
        ),

        (
            "A storage drive keeps data permanently.",
            "A CPU executes program instructions.",
            0
        )
    ]

    added = 0
    skipped = 0

    for text_a, text_b, label in new_pairs:

        result = manager.add_pair(
            text_a,
            text_b,
            label
        )

        if result["success"]:

            added += 1

            print(
                f"\nADDED: {text_a}"
            )

        else:

            skipped += 1

            print(
                f"\nSKIPPED: {result['message']}"
            )

    print("\n================================")
    print("EXPANSION SUMMARY")
    print("================================")

    print(
        "Added:",
        added
    )

    print(
        "Skipped:",
        skipped
    )

    print(
        "Dataset statistics:",
        manager.statistics()
    )


if __name__ == "__main__":

    main()