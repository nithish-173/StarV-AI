import json
from pathlib import Path


dataset_file = (
    Path(__file__).parent
    / "paraphrase_pairs.jsonl"
)


pairs = []

with open(
    dataset_file,
    "r",
    encoding="utf-8"
) as file:

    for line in file:

        line = line.strip()

        if not line:
            continue

        item = json.loads(line)

        required = {
            "text_a",
            "text_b",
            "label"
        }

        if not required.issubset(item):
            continue

        if item["label"] not in (0, 1):
            continue

        pairs.append(item)


same = sum(
    1
    for pair in pairs
    if pair["label"] == 1
)

different = sum(
    1
    for pair in pairs
    if pair["label"] == 0
)


print("================================")
print("PARAPHRASE DATASET TEST")
print("================================")

print("\nTotal pairs :", len(pairs))
print("Same        :", same)
print("Different   :", different)

print("\nFirst pair:")

print("Text A:")
print(pairs[0]["text_a"])

print("\nText B:")
print(pairs[0]["text_b"])

print("\nLabel:")
print(pairs[0]["label"])

print("\n================================")
print("PARAPHRASE DATASET TEST COMPLETE")
print("================================")