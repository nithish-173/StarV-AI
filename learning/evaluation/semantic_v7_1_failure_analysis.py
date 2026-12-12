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
# LOAD BENCHMARK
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
# CATEGORY DEFINITIONS
# ============================================================

CATEGORIES = {
    "CPU / Processor": [
        "cpu",
        "processor",
        "instruction execution",
        "computations",
    ],

    "Display / Monitor": [
        "monitor",
        "display",
        "screen",
        "visual output",
        "graphics",
    ],

    "RAM / Memory": [
        "ram",
        "memory",
        "temporary storage",
        "working storage",
        "active tasks",
    ],

    "Keyboard / Input": [
        "keyboard",
        "input",
        "enter information",
        "user input",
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
        "computer hardware",
    ],
}


def detect_category(text_a, text_b):

    combined_text = (
        f"{text_a} {text_b}"
    ).lower()

    scores = {}

    for category, keywords in CATEGORIES.items():

        score = 0

        for keyword in keywords:

            if keyword.lower() in combined_text:
                score += 1

        scores[category] = score

    best_category = max(
        scores,
        key=scores.get,
    )

    if scores[best_category] == 0:
        return "Other"

    return best_category


# ============================================================
# FAILURE COLLECTION
# ============================================================

same_failures = []

total_same = 0
total_different = 0


# ============================================================
# RUN ANALYSIS
# ============================================================

with torch.no_grad():

    for index, record in enumerate(
        records,
        start=1,
    ):

        expected_label = get_label(record)

        # We only care about SAME benchmark pairs.
        if expected_label != 1:
            total_different += 1
            continue

        total_same += 1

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

        encoded = tokenizer.encode_pair(
            text_a,
            text_b,
            max_length=MAX_SEQUENCE_LENGTH,
        )

        token_ids = encoded["token_ids"]
        segment_ids = encoded["segment_ids"]
        attention_mask = encoded["attention_mask"]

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

        logits = model(
            token_ids=input_ids,
            segment_ids=segment_ids_tensor,
            attention_mask=attention_mask_tensor,
        )

        probability_same = torch.sigmoid(
            logits
        ).item()

        predicted_label = (
            1
            if probability_same >= THRESHOLD
            else 0
        )

        # Only collect failed SAME predictions.
        if predicted_label == 0:

            category = detect_category(
                text_a,
                text_b,
            )

            same_failures.append(
                {
                    "pair": index,
                    "category": category,
                    "text_a": text_a,
                    "text_b": text_b,
                    "probability_same": probability_same,
                }
            )


# ============================================================
# PRINT HEADER
# ============================================================

print()
print("=" * 70)
print("V7.1 SAME FAILURE ANALYSIS")
print("=" * 70)

print(f"Total benchmark pairs : {len(records)}")
print(f"SAME pairs             : {total_same}")
print(f"DIFFERENT pairs        : {total_different}")
print(f"SAME failures          : {len(same_failures)}")
print(f"Threshold              : {THRESHOLD}")


# ============================================================
# PRINT FAILURES
# ============================================================

print()
print("=" * 70)
print("FAILED SAME PAIRS")
print("=" * 70)


if not same_failures:

    print("No SAME failures found.")

else:

    for failure in same_failures:

        print()
        print(
            f"Pair {failure['pair']} "
            f"| Category: {failure['category']}"
        )

        print(
            f"A: {failure['text_a']}"
        )

        print(
            f"B: {failure['text_b']}"
        )

        print(
            f"SAME probability: "
            f"{failure['probability_same']:.4f}"
        )


# ============================================================
# CATEGORY SUMMARY
# ============================================================

category_counts = {}

for failure in same_failures:

    category = failure["category"]

    if category not in category_counts:
        category_counts[category] = 0

    category_counts[category] += 1


# ============================================================
# PRINT CATEGORY SUMMARY
# ============================================================

print()
print("=" * 70)
print("FAILURE CATEGORY SUMMARY")
print("=" * 70)

if not category_counts:

    print("No failure categories.")

else:

    sorted_categories = sorted(
        category_counts.items(),
        key=lambda item: (-item[1], item[0]),
    )

    for category, count in sorted_categories:

        print(
            f"{category:<25} : {count}"
        )


# ============================================================
# FAILURE RATE
# ============================================================

if total_same > 0:

    failure_rate = (
        len(same_failures)
        / total_same
    ) * 100

else:

    failure_rate = 0.0


print()
print("=" * 70)
print("SAME FAILURE RATE")
print("=" * 70)

print(
    f"SAME failure rate : "
    f"{failure_rate:.2f}%"
)

print("=" * 70)