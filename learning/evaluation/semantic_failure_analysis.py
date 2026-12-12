import json
from pathlib import Path


BENCHMARK_FILE = Path("learning/dataset/unseen_paraphrase_pairs.jsonl")


def load_pairs():
    pairs = []

    with open(BENCHMARK_FILE, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            data = json.loads(line)

            pairs.append({
                "line": line_number,
                "text_a": data["text_a"],
                "text_b": data["text_b"],
                "label": data["label"],
            })

    return pairs


def main():
    print("=" * 45)
    print("SEMANTIC FAILURE ANALYSIS")
    print("=" * 45)

    pairs = load_pairs()

    print(f"\nTotal benchmark pairs: {len(pairs)}")

    # These are the failures from the latest benchmark.
    failures = {
        5: {
            "similarity": -0.2017,
            "prediction": "DIFFERENT",
            "reason": "SAME → DIFFERENT",
        },
        12: {
            "similarity": -0.2008,
            "prediction": "DIFFERENT",
            "reason": "SAME → DIFFERENT",
        },
        24: {
            "similarity": 0.9843,
            "prediction": "SAME",
            "reason": "DIFFERENT → SAME",
        },
        27: {
            "similarity": 0.8690,
            "prediction": "SAME",
            "reason": "DIFFERENT → SAME",
        },
        28: {
            "similarity": 0.9596,
            "prediction": "SAME",
            "reason": "DIFFERENT → SAME",
        },
        29: {
            "similarity": 0.8652,
            "prediction": "SAME",
            "reason": "DIFFERENT → SAME",
        },
        30: {
            "similarity": 0.9831,
            "prediction": "SAME",
            "reason": "DIFFERENT → SAME",
        },
    }

    print("\n" + "=" * 45)
    print("FAILED PAIRS")
    print("=" * 45)

    for pair_number, info in failures.items():

        pair = pairs[pair_number - 1]

        actual = "SAME" if pair["label"] == 1 else "DIFFERENT"

        print(f"\nPair {pair_number}")
        print("-" * 45)

        print("Text A:")
        print(pair["text_a"])

        print("\nText B:")
        print(pair["text_b"])

        print(f"\nActual      : {actual}")
        print(f"Predicted   : {info['prediction']}")
        print(f"Similarity  : {info['similarity']:.4f}")
        print(f"Failure     : {info['reason']}")

    same_to_different = []
    different_to_same = []

    for pair_number, info in failures.items():

        if info["reason"] == "SAME → DIFFERENT":
            same_to_different.append(pair_number)

        elif info["reason"] == "DIFFERENT → SAME":
            different_to_same.append(pair_number)

    print("\n" + "=" * 45)
    print("FAILURE CATEGORIES")
    print("=" * 45)

    print(
        f"\nSAME → DIFFERENT failures: "
        f"{len(same_to_different)}"
    )

    print(
        f"Pairs: {same_to_different}"
    )

    print(
        f"\nDIFFERENT → SAME failures: "
        f"{len(different_to_same)}"
    )

    print(
        f"Pairs: {different_to_same}"
    )

    print("\n" + "=" * 45)
    print("INITIAL DIAGNOSIS")
    print("=" * 45)

    print("""
1. SAME → DIFFERENT
   The model is missing some paraphrase relationships.

2. DIFFERENT → SAME
   The model is creating very high similarity between
   unrelated computer concepts.

3. The DIFFERENT → SAME problem is currently more serious.

4. Vocabulary compatibility is already PASS.

5. Therefore, vocabulary rebuilding is NOT the next target.

6. The next investigation target is the semantic model
   and its training representation.
""")

    print("=" * 45)
    print("FAILURE ANALYSIS COMPLETE")
    print("=" * 45)


if __name__ == "__main__":
    main()