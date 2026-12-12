import json
from pathlib import Path


DATASET_FILE = (
    Path(__file__).parent /
    "semantic_pairs.jsonl"
)


def load_dataset():

    if not DATASET_FILE.exists():

        print("Dataset file not found:")
        print(DATASET_FILE)

        return []

    pairs = []

    with open(
        DATASET_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            try:

                item = json.loads(line)

                pairs.append(item)

            except json.JSONDecodeError as error:

                print(
                    f"Invalid JSON at line "
                    f"{line_number}: {error}"
                )

    return pairs


def main():

    print("================================")
    print("SEMANTIC DATASET TEST")
    print("================================")

    dataset = load_dataset()

    print(
        f"\nTotal semantic pairs: "
        f"{len(dataset)}"
    )

    for index, item in enumerate(
        dataset,
        start=1
    ):

        print("\n------------------------------")

        print(
            f"Pair {index}"
        )

        print(
            "Text A:",
            item.get("text_a")
        )

        print(
            "Text B:",
            item.get("text_b")
        )

        print(
            "Label:",
            item.get("label")
        )


if __name__ == "__main__":
    main()