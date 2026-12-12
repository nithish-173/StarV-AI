import json
import sys
from collections import Counter
from pathlib import Path

import torch

# ---------------------------------------------------------
# Project root
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------
# Imports
# ---------------------------------------------------------

from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7
from learning.dataset.semantic_pair_tokenizer_v7 import SemanticPairTokenizerV7

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

MODEL_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_2.pt"
)

VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_2_vocabulary.json"
)

BENCHMARK_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

THRESHOLD = 0.5
DEVICE = torch.device("cpu")

# ---------------------------------------------------------
# Category detection
#
# This is ONLY for failure analysis/reporting.
# It does NOT affect model prediction.
# ---------------------------------------------------------

CATEGORY_KEYWORDS = {
    "CPU / Processor": [
        "cpu",
        "processor",
        "instruction",
        "computation",
        "calculation",
    ],

    "Display / Monitor": [
        "monitor",
        "display",
        "screen",
        "visual",
        "graphics",
    ],

    "RAM / Memory": [
        "ram",
        "memory",
        "temporary storage",
        "working storage",
        "working data",
        "active tasks",
    ],

    "Keyboard / Input": [
        "keyboard",
        "input",
        "enter text",
        "user input",
        "text input",
        "enter information",
    ],

    "SSD / Storage": [
        "ssd",
        "solid-state",
        "storage",
        "files",
        "permanent storage",
    ],

    "OS / System Software": [
        "os",
        "operating system",
        "system software",
        "hardware resources",
        "hardware",
    ],
}


def detect_category(text_a, text_b):
    """
    Analysis-only category detection.

    This function does NOT modify model behavior.
    """

    combined = (
        f"{text_a} {text_b}"
    ).lower()

    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():

        score = 0

        for keyword in keywords:

            if keyword in combined:
                score += 1

        scores[category] = score

    best_category = max(
        scores,
        key=scores.get
    )

    if scores[best_category] == 0:
        return "Other"

    return best_category


# ---------------------------------------------------------
# Load vocabulary
# ---------------------------------------------------------

with open(
    VOCABULARY_FILE,
    "r",
    encoding="utf-8"
) as f:

    vocabulary_data = json.load(f)


if isinstance(vocabulary_data, dict):

    if "vocabulary" in vocabulary_data:
        vocabulary = vocabulary_data["vocabulary"]

    elif "token_to_id" in vocabulary_data:
        vocabulary = vocabulary_data["token_to_id"]

    else:
        vocabulary = vocabulary_data

else:
    raise ValueError(
        "Unsupported vocabulary file format."
    )


vocabulary = {
    token: int(token_id)
    for token, token_id in vocabulary.items()
}

# ---------------------------------------------------------
# Load tokenizer
# ---------------------------------------------------------

tokenizer = SemanticPairTokenizerV7()

tokenizer.token_to_id = vocabulary

tokenizer.id_to_token = {
    token_id: token
    for token, token_id in vocabulary.items()
}

# ---------------------------------------------------------
# Load model
# ---------------------------------------------------------

model = SemanticPairTransformerV7(
    vocab_size=len(vocabulary)
)

checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE
)

if (
    isinstance(checkpoint, dict)
    and "model_state_dict" in checkpoint
):

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(
        checkpoint
    )

model.to(DEVICE)
model.eval()

# ---------------------------------------------------------
# Load protected benchmark
# ---------------------------------------------------------

records = []

with open(
    BENCHMARK_FILE,
    "r",
    encoding="utf-8"
) as f:

    for line in f:

        line = line.strip()

        if not line:
            continue

        records.append(
            json.loads(line)
        )

# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

failures = []

category_failures = Counter()
category_total = Counter()

same_total = 0
same_correct = 0

different_total = 0
different_correct = 0

with torch.no_grad():

    for index, record in enumerate(
        records,
        start=1
    ):

        text_a = record["text_a"]
        text_b = record["text_b"]

        expected_label = int(
            record["label"]
        )

        expected = (
            "SAME"
            if expected_label == 1
            else "DIFFERENT"
        )

        category = detect_category(
            text_a,
            text_b
        )

        category_total[category] += 1

        encoded = tokenizer.encode_pair(
            text_a,
            text_b
        )

        input_ids = torch.tensor(
            [encoded["token_ids"]],
            dtype=torch.long,
            device=DEVICE
        )

        segment_ids = torch.tensor(
            [encoded["segment_ids"]],
            dtype=torch.long,
            device=DEVICE
        )

        attention_mask = torch.tensor(
            [encoded["attention_mask"]],
            dtype=torch.long,
            device=DEVICE
        )

        logits = model(
            token_ids=input_ids,
            segment_ids=segment_ids,
            attention_mask=attention_mask
        )

        probability = torch.sigmoid(
            logits
        ).item()

        predicted = (
            "SAME"
            if probability >= THRESHOLD
            else "DIFFERENT"
        )

        if expected == "SAME":

            same_total += 1

            if predicted == "SAME":
                same_correct += 1

            else:

                failures.append(
                    {
                        "index": index,
                        "category": category,
                        "expected": expected,
                        "predicted": predicted,
                        "probability": probability,
                        "text_a": text_a,
                        "text_b": text_b,
                    }
                )

                category_failures[
                    category
                ] += 1

        else:

            different_total += 1

            if predicted == "DIFFERENT":
                different_correct += 1

            else:

                failures.append(
                    {
                        "index": index,
                        "category": category,
                        "expected": expected,
                        "predicted": predicted,
                        "probability": probability,
                        "text_a": text_a,
                        "text_b": text_b,
                    }
                )

                category_failures[
                    category
                ] += 1

# ---------------------------------------------------------
# Metrics
# ---------------------------------------------------------

same_accuracy = (
    same_correct / same_total * 100
    if same_total
    else 0.0
)

different_accuracy = (
    different_correct / different_total * 100
    if different_total
    else 0.0
)

overall_correct = (
    same_correct
    + different_correct
)

overall_total = (
    same_total
    + different_total
)

overall_accuracy = (
    overall_correct / overall_total * 100
    if overall_total
    else 0.0
)

# ---------------------------------------------------------
# Report
# ---------------------------------------------------------

print()
print("=" * 65)
print("V7.2 FAILURE ANALYSIS")
print("=" * 65)

print()
print("BENCHMARK")
print("-" * 65)

print(
    f"Total pairs        : {overall_total}"
)

print(
    f"SAME pairs         : {same_total}"
)

print(
    f"DIFFERENT pairs    : {different_total}"
)

print(
    f"Overall accuracy   : {overall_accuracy:.2f}%"
)

print(
    f"SAME accuracy      : {same_accuracy:.2f}%"
)

print(
    f"DIFFERENT accuracy : {different_accuracy:.2f}%"
)

# ---------------------------------------------------------
# Category summary
# ---------------------------------------------------------

print()
print("=" * 65)
print("CATEGORY FAILURE SUMMARY")
print("=" * 65)

for category in CATEGORY_KEYWORDS:

    total = category_total.get(
        category,
        0
    )

    failures_count = category_failures.get(
        category,
        0
    )

    if total > 0:

        failure_rate = (
            failures_count / total * 100
        )

        print(
            f"{category:<25} : "
            f"{failures_count} failures / "
            f"{total} pairs "
            f"({failure_rate:.2f}%)"
        )

# ---------------------------------------------------------
# Failure details
# ---------------------------------------------------------

print()
print("=" * 65)
print("FAILURE DETAILS")
print("=" * 65)

if failures:

    for failure in failures:

        print()
        print(
            f"{failure['index']:02d}. "
            f"[{failure['category']}]"
        )

        print(
            f"Expected   : {failure['expected']}"
        )

        print(
            f"Predicted  : {failure['predicted']}"
        )

        print(
            f"Probability: "
            f"{failure['probability']:.4f}"
        )

        print(
            f"A: {failure['text_a']}"
        )

        print(
            f"B: {failure['text_b']}"
        )

else:

    print()
    print("No failures found.")

# ---------------------------------------------------------
# Final diagnosis
# ---------------------------------------------------------

print()
print("=" * 65)
print("V7.2 DIAGNOSIS")
print("=" * 65)

if (
    different_accuracy == 100.0
    and same_accuracy < 70.0
):

    print(
        "Primary pattern:"
    )

    print(
        "Strong DIFFERENT detection, "
        "but weak SAME semantic generalization."
    )

elif overall_accuracy >= 80.0:

    print(
        "Primary pattern:"
    )

    print(
        "Robustness is showing strong improvement."
    )

else:

    print(
        "Primary pattern:"
    )

    print(
        "Both classification directions need further analysis."
    )

print()
print("=" * 65)