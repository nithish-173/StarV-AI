import sys
import json
from pathlib import Path

import torch


# ============================================================
# PROJECT ROOT / PYTHON PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7
from learning.dataset.semantic_pair_tokenizer_v7 import SemanticPairTokenizerV7


# ============================================================
# PATHS
# ============================================================

MODEL_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_1.pt"
)

VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_1_vocabulary.json"
)

BENCHMARK_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_SEQUENCE_LENGTH = 256
THRESHOLD = 0.5

DEVICE = torch.device("cpu")


# ============================================================
# LOAD VOCABULARY
# ============================================================

tokenizer = SemanticPairTokenizerV7.build_from_vocabulary_file(
    VOCABULARY_FILE
)

with open(VOCABULARY_FILE, "r", encoding="utf-8") as file:
    vocabulary_data = json.load(file)

if isinstance(vocabulary_data, dict):

    if "vocabulary" in vocabulary_data:
        vocab_size = len(vocabulary_data["vocabulary"])

    elif "token_to_id" in vocabulary_data:
        vocab_size = len(vocabulary_data["token_to_id"])

    else:
        vocab_size = len(vocabulary_data)

else:
    vocab_size = len(vocabulary_data)


# ============================================================
# LOAD MODEL
# ============================================================

model = SemanticPairTransformerV7(
    vocab_size=vocab_size,
    embedding_dim=128,
    num_heads=4,
    num_layers=2,
    feedforward_dim=256,
    max_sequence_length=MAX_SEQUENCE_LENGTH,
    dropout=0.1,
    num_segments=2,
)

state_dict = torch.load(
    MODEL_FILE,
    map_location=DEVICE,
)

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()


# ============================================================
# LOAD BENCHMARK DATASET
# ============================================================

records = []

with open(BENCHMARK_FILE, "r", encoding="utf-8") as file:

    for line in file:

        line = line.strip()

        if not line:
            continue

        records.append(json.loads(line))


# ============================================================
# HELPERS
# ============================================================

def get_text(record, key1, key2):
    """
    Supports both:
    text_a / text_b
    and
    sentence_a / sentence_b
    """

    if key1 in record:
        return record[key1]

    if key2 in record:
        return record[key2]

    raise KeyError(
        f"Missing text fields: {key1} / {key2}"
    )


def get_label(record):

    label = record["label"]

    if isinstance(label, str):

        label_upper = label.upper()

        if label_upper == "SAME":
            return 1

        if label_upper == "DIFFERENT":
            return 0

    return int(label)


# ============================================================
# EVALUATION COUNTERS
# ============================================================

correct = 0

same_total = 0
same_correct = 0

different_total = 0
different_correct = 0

same_failures = []
different_failures = []


# ============================================================
# BENCHMARK HEADER
# ============================================================

print()
print("=" * 70)
print("V7.1 SEMANTIC ROBUSTNESS BENCHMARK")
print("=" * 70)

print(f"Model     : {MODEL_FILE}")
print(f"Vocabulary: {VOCABULARY_FILE}")
print(f"Dataset   : {BENCHMARK_FILE}")
print(f"Threshold : {THRESHOLD}")
print(f"Records   : {len(records)}")

print()
print("-" * 70)


# ============================================================
# RUN BENCHMARK
# ============================================================

with torch.no_grad():

    for index, record in enumerate(records, start=1):

        text_a = get_text(
            record,
            "text_a",
            "sentence_a",
        )

        text_b = get_text(
            record,
            "text_b",
            "sentence_b",
        )

        expected_label = get_label(record)


        # ----------------------------------------------------
        # ENCODE PAIR
        # ----------------------------------------------------

        encoded = tokenizer.encode_pair(
            text_a,
            text_b,
            max_length=MAX_SEQUENCE_LENGTH,
        )

        token_ids = encoded["token_ids"]
        segment_ids = encoded["segment_ids"]
        attention_mask = encoded["attention_mask"]


        # ----------------------------------------------------
        # CONVERT TO TENSORS
        # ----------------------------------------------------

        input_ids = torch.tensor(
            token_ids,
            dtype=torch.long,
            device=DEVICE,
        ).unsqueeze(0)

        segment_ids_tensor = torch.tensor(
            segment_ids,
            dtype=torch.long,
            device=DEVICE,
        ).unsqueeze(0)

        attention_mask_tensor = torch.tensor(
            attention_mask,
            dtype=torch.long,
            device=DEVICE,
        ).unsqueeze(0)


        # ----------------------------------------------------
        # MODEL PREDICTION
        # ----------------------------------------------------

        logits = model(
            token_ids=input_ids,
            segment_ids=segment_ids_tensor,
            attention_mask=attention_mask_tensor,
        )

        probability_same = torch.sigmoid(logits).item()

        predicted_label = (
            1
            if probability_same >= THRESHOLD
            else 0
        )


        # ----------------------------------------------------
        # LABEL TEXT
        # ----------------------------------------------------

        expected_text = (
            "SAME"
            if expected_label == 1
            else "DIFFERENT"
        )

        predicted_text = (
            "SAME"
            if predicted_label == 1
            else "DIFFERENT"
        )

        is_correct = predicted_label == expected_label


        # ----------------------------------------------------
        # OVERALL STATISTICS
        # ----------------------------------------------------

        if is_correct:
            correct += 1


        # ----------------------------------------------------
        # SAME STATISTICS
        # ----------------------------------------------------

        if expected_label == 1:

            same_total += 1

            if is_correct:

                same_correct += 1

            else:

                same_failures.append(
                    (
                        index,
                        text_a,
                        text_b,
                        probability_same,
                    )
                )


        # ----------------------------------------------------
        # DIFFERENT STATISTICS
        # ----------------------------------------------------

        else:

            different_total += 1

            if is_correct:

                different_correct += 1

            else:

                different_failures.append(
                    (
                        index,
                        text_a,
                        text_b,
                        probability_same,
                    )
                )


        # ----------------------------------------------------
        # PRINT RESULT
        # ----------------------------------------------------

        status = (
            "PASS"
            if is_correct
            else "FAIL"
        )

        print(
            f"[{index:02d}] "
            f"Expected: {expected_text:<10} "
            f"Predicted: {predicted_text:<10} "
            f"Probability: {probability_same:.4f} "
            f"{status}"
        )


# ============================================================
# FINAL RESULTS
# ============================================================

total = len(records)

overall_accuracy = (
    (correct / total) * 100
    if total > 0
    else 0.0
)

same_accuracy = (
    (same_correct / same_total) * 100
    if same_total > 0
    else 0.0
)

different_accuracy = (
    (different_correct / different_total) * 100
    if different_total > 0
    else 0.0
)


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 70)
print("V7.1 ROBUSTNESS RESULTS")
print("=" * 70)

print(f"Total pairs       : {total}")
print(f"SAME pairs        : {same_total}")
print(f"DIFFERENT pairs   : {different_total}")
print(f"Correct           : {correct}")
print(f"Incorrect         : {total - correct}")

print(f"Overall accuracy  : {overall_accuracy:.2f}%")
print(f"SAME accuracy     : {same_accuracy:.2f}%")
print(f"DIFFERENT accuracy: {different_accuracy:.2f}%")

print(f"Threshold         : {THRESHOLD}")


# ============================================================
# SAME FAILURES
# ============================================================

print()
print("=" * 70)
print("SAME FAILURES")
print("=" * 70)

if not same_failures:

    print("None")

else:

    for (
        index,
        text_a,
        text_b,
        probability,
    ) in same_failures:

        print()
        print(f"Pair {index}")
        print(f"A: {text_a}")
        print(f"B: {text_b}")
        print(f"SAME probability: {probability:.4f}")


# ============================================================
# DIFFERENT FAILURES
# ============================================================

print()
print("=" * 70)
print("DIFFERENT FAILURES")
print("=" * 70)

if not different_failures:

    print("None")

else:

    for (
        index,
        text_a,
        text_b,
        probability,
    ) in different_failures:

        print()
        print(f"Pair {index}")
        print(f"A: {text_a}")
        print(f"B: {text_b}")
        print(f"SAME probability: {probability:.4f}")


# ============================================================
# FINAL STATUS
# ============================================================

print()
print("=" * 70)

if overall_accuracy >= 90.0:

    print("V7.1 ROBUSTNESS STATUS: STRONG")

elif overall_accuracy >= 75.0:

    print("V7.1 ROBUSTNESS STATUS: IMPROVED")

else:

    print("V7.1 ROBUSTNESS STATUS: NEEDS IMPROVEMENT")

print("=" * 70)