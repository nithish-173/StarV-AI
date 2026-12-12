from pathlib import Path
import json


DATASET_PATH = (
    Path(__file__).resolve().parent / "unseen_paraphrase_pairs.jsonl"
)


def load_dataset():
    pairs = []

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                )

            pairs.append(item)

    return pairs


def validate_dataset(pairs):
    required_fields = {"text_a", "text_b", "label"}

    for index, pair in enumerate(pairs, start=1):
        if not required_fields.issubset(pair.keys()):
            missing = required_fields - set(pair.keys())
            raise ValueError(
                f"Pair {index} is missing fields: {missing}"
            )

        if not isinstance(pair["text_a"], str) or not pair["text_a"].strip():
            raise ValueError(
                f"Pair {index} has invalid text_a"
            )

        if not isinstance(pair["text_b"], str) or not pair["text_b"].strip():
            raise ValueError(
                f"Pair {index} has invalid text_b"
            )

        if pair["label"] not in (0, 1):
            raise ValueError(
                f"Pair {index} has invalid label: {pair['label']}"
            )


def get_label_counts(pairs):
    same = sum(1 for pair in pairs if pair["label"] == 1)
    different = sum(1 for pair in pairs if pair["label"] == 0)

    return same, different


def main():
    print("================================")
    print("UNSEEN PARAPHRASE DATASET TEST")
    print("================================")
    print()

    pairs = load_dataset()

    validate_dataset(pairs)

    same, different = get_label_counts(pairs)

    print(f"Dataset path : {DATASET_PATH}")
    print()
    print(f"Total pairs : {len(pairs)}")
    print(f"Same        : {same}")
    print(f"Different   : {different}")
    print()

    if len(pairs) != 30:
        raise ValueError(
            f"Expected 30 pairs, found {len(pairs)}"
        )

    if same != 15:
        raise ValueError(
            f"Expected 15 SAME pairs, found {same}"
        )

    if different != 15:
        raise ValueError(
            f"Expected 15 DIFFERENT pairs, found {different}"
        )

    print("Dataset validation : PASS")
    print()

    print("First pair:")
    print(f"Text A:")
    print(pairs[0]["text_a"])
    print()
    print("Text B:")
    print(pairs[0]["text_b"])
    print()
    print(f"Label: {pairs[0]['label']}")
    print()

    print("================================")
    print("UNSEEN PARAPHRASE DATASET TEST COMPLETE")
    print("================================")


if __name__ == "__main__":
    main()