import json
import sys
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
# Load vocabulary
# ---------------------------------------------------------

with open(VOCABULARY_FILE, "r", encoding="utf-8") as f:
    vocabulary_data = json.load(f)

if isinstance(vocabulary_data, dict):

    if "vocabulary" in vocabulary_data:
        vocabulary = vocabulary_data["vocabulary"]

    elif "token_to_id" in vocabulary_data:
        vocabulary = vocabulary_data["token_to_id"]

    else:
        vocabulary = vocabulary_data

else:
    raise ValueError("Unsupported vocabulary file format.")

# Ensure token IDs are integers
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

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.to(DEVICE)
model.eval()

# ---------------------------------------------------------
# Load protected benchmark
# ---------------------------------------------------------

records = []

with open(BENCHMARK_FILE, "r", encoding="utf-8") as f:

    for line in f:

        line = line.strip()

        if not line:
            continue

        records.append(json.loads(line))

# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

total = len(records)

same_total = 0
different_total = 0

same_correct = 0
different_correct = 0

correct = 0

failures = []

with torch.no_grad():

    for index, record in enumerate(records, start=1):

        text_a = record["text_a"]
        text_b = record["text_b"]

        # Dataset format:
        # 1 = SAME
        # 0 = DIFFERENT
        expected_label = int(record["label"])

        expected = (
            "SAME"
            if expected_label == 1
            else "DIFFERENT"
        )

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

        probability = torch.sigmoid(logits).item()

        predicted = (
            "SAME"
            if probability >= THRESHOLD
            else "DIFFERENT"
        )

        # -------------------------------------------------
        # Counters
        # -------------------------------------------------

        if expected == "SAME":

            same_total += 1

            if predicted == expected:
                same_correct += 1
                correct += 1

            else:
                failures.append(
                    {
                        "index": index,
                        "expected": expected,
                        "predicted": predicted,
                        "probability": probability,
                        "text_a": text_a,
                        "text_b": text_b,
                    }
                )

        else:

            different_total += 1

            if predicted == expected:
                different_correct += 1
                correct += 1

            else:
                failures.append(
                    {
                        "index": index,
                        "expected": expected,
                        "predicted": predicted,
                        "probability": probability,
                        "text_a": text_a,
                        "text_b": text_b,
                    }
                )

# ---------------------------------------------------------
# Metrics
# ---------------------------------------------------------

overall_accuracy = (
    correct / total * 100
    if total > 0
    else 0.0
)

same_accuracy = (
    same_correct / same_total * 100
    if same_total > 0
    else 0.0
)

different_accuracy = (
    different_correct / different_total * 100
    if different_total > 0
    else 0.0
)

# ---------------------------------------------------------
# Results
# ---------------------------------------------------------

print()
print("=" * 60)
print("V7.2 SEMANTIC ROBUSTNESS BENCHMARK")
print("=" * 60)

print(f"Total pairs       : {total}")
print(f"SAME pairs        : {same_total}")
print(f"DIFFERENT pairs   : {different_total}")
print(f"Correct           : {correct}")
print(f"Incorrect         : {total - correct}")

print(f"Overall accuracy  : {overall_accuracy:.2f}%")
print(f"SAME accuracy     : {same_accuracy:.2f}%")
print(f"DIFFERENT accuracy: {different_accuracy:.2f}%")

print(f"Threshold         : {THRESHOLD}")

# ---------------------------------------------------------
# Status
# ---------------------------------------------------------

if overall_accuracy >= 80.0:
    status = "GOOD"

elif overall_accuracy >= 70.0:
    status = "IMPROVED"

else:
    status = "NEEDS IMPROVEMENT"

print()
print(f"V7.2 ROBUSTNESS STATUS: {status}")

# ---------------------------------------------------------
# Failure details
# ---------------------------------------------------------

if failures:

    print()
    print("-" * 60)
    print("FAILURES")
    print("-" * 60)

    for failure in failures:

        print(
            f"{failure['index']:02d}. "
            f"Expected={failure['expected']} | "
            f"Predicted={failure['predicted']} | "
            f"Probability={failure['probability']:.4f}"
        )

        print(f"    A: {failure['text_a']}")
        print(f"    B: {failure['text_b']}")

else:

    print()
    print("No benchmark failures.")

print()
print("=" * 60)