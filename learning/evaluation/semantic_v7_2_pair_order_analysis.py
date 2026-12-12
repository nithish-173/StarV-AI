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

DEVICE = torch.device("cpu")
THRESHOLD = 0.5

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
# Prediction function
# ---------------------------------------------------------

def predict_pair(
    text_a,
    text_b
):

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

    with torch.no_grad():

        logits = model(
            token_ids=input_ids,
            segment_ids=segment_ids,
            attention_mask=attention_mask
        )

        probability = torch.sigmoid(
            logits
        ).item()

    prediction = (
        "SAME"
        if probability >= THRESHOLD
        else "DIFFERENT"
    )

    return probability, prediction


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
# Pair-order analysis
# ---------------------------------------------------------

results = []

for index, record in enumerate(
    records,
    start=1
):

    text_a = record["text_a"]
    text_b = record["text_b"]

    label = int(
        record["label"]
    )

    expected = (
        "SAME"
        if label == 1
        else "DIFFERENT"
    )

    # Original order
    probability_ab, prediction_ab = predict_pair(
        text_a,
        text_b
    )

    # Reversed order
    probability_ba, prediction_ba = predict_pair(
        text_b,
        text_a
    )

    probability_difference = abs(
        probability_ab
        - probability_ba
    )

    prediction_consistent = (
        prediction_ab == prediction_ba
    )

    results.append(
        {
            "index": index,
            "expected": expected,
            "probability_ab": probability_ab,
            "probability_ba": probability_ba,
            "prediction_ab": prediction_ab,
            "prediction_ba": prediction_ba,
            "probability_difference": probability_difference,
            "prediction_consistent": prediction_consistent,
            "text_a": text_a,
            "text_b": text_b,
        }
    )

# ---------------------------------------------------------
# Statistics
# ---------------------------------------------------------

same_results = [
    r for r in results
    if r["expected"] == "SAME"
]

different_results = [
    r for r in results
    if r["expected"] == "DIFFERENT"
]

# Prediction consistency
consistent_count = sum(
    1
    for r in results
    if r["prediction_consistent"]
)

prediction_consistency = (
    consistent_count
    / len(results)
    * 100
)

# Probability difference
average_probability_difference = (
    sum(
        r["probability_difference"]
        for r in results
    )
    / len(results)
)

same_probability_difference = (
    sum(
        r["probability_difference"]
        for r in same_results
    )
    / len(same_results)
)

different_probability_difference = (
    sum(
        r["probability_difference"]
        for r in different_results
    )
    / len(different_results)
)

# ---------------------------------------------------------
# Accuracy in each order
# ---------------------------------------------------------

ab_correct = sum(
    1
    for r in results
    if r["prediction_ab"] == r["expected"]
)

ba_correct = sum(
    1
    for r in results
    if r["prediction_ba"] == r["expected"]
)

ab_accuracy = (
    ab_correct
    / len(results)
    * 100
)

ba_accuracy = (
    ba_correct
    / len(results)
    * 100
)

# ---------------------------------------------------------
# SAME pair order analysis
# ---------------------------------------------------------

same_ab_correct = sum(
    1
    for r in same_results
    if r["prediction_ab"] == "SAME"
)

same_ba_correct = sum(
    1
    for r in same_results
    if r["prediction_ba"] == "SAME"
)

same_ab_accuracy = (
    same_ab_correct
    / len(same_results)
    * 100
)

same_ba_accuracy = (
    same_ba_correct
    / len(same_results)
    * 100
)

# ---------------------------------------------------------
# DIFFERENT pair order analysis
# ---------------------------------------------------------

different_ab_correct = sum(
    1
    for r in different_results
    if r["prediction_ab"] == "DIFFERENT"
)

different_ba_correct = sum(
    1
    for r in different_results
    if r["prediction_ba"] == "DIFFERENT"
)

different_ab_accuracy = (
    different_ab_correct
    / len(different_results)
    * 100
)

different_ba_accuracy = (
    different_ba_correct
    / len(different_results)
    * 100
)

# ---------------------------------------------------------
# Report
# ---------------------------------------------------------

print()
print("=" * 72)
print("V7.2 PAIR-ORDER ANALYSIS")
print("=" * 72)

print()
print("Diagnostic only.")
print("No model weights were modified.")
print("Protected benchmark was not modified.")

print()
print("=" * 72)
print("OVERALL")
print("=" * 72)

print(
    f"Total pairs                  : "
    f"{len(results)}"
)

print(
    f"Original order accuracy      : "
    f"{ab_accuracy:.2f}%"
)

print(
    f"Reversed order accuracy      : "
    f"{ba_accuracy:.2f}%"
)

print(
    f"Prediction consistency       : "
    f"{prediction_consistency:.2f}%"
)

print(
    f"Average probability change   : "
    f"{average_probability_difference:.4f}"
)

print()
print("=" * 72)
print("SAME PAIRS")
print("=" * 72)

print(
    f"Original order accuracy      : "
    f"{same_ab_accuracy:.2f}%"
)

print(
    f"Reversed order accuracy      : "
    f"{same_ba_accuracy:.2f}%"
)

print(
    f"Average probability change   : "
    f"{same_probability_difference:.4f}"
)

print()
print("=" * 72)
print("DIFFERENT PAIRS")
print("=" * 72)

print(
    f"Original order accuracy      : "
    f"{different_ab_accuracy:.2f}%"
)

print(
    f"Reversed order accuracy      : "
    f"{different_ba_accuracy:.2f}%"
)

print(
    f"Average probability change   : "
    f"{different_probability_difference:.4f}"
)

# ---------------------------------------------------------
# Detailed pair analysis
# ---------------------------------------------------------

print()
print("=" * 72)
print("PAIR-BY-PAIR ORDER COMPARISON")
print("=" * 72)

for result in results:

    changed = (
        "YES"
        if not result["prediction_consistent"]
        else "NO"
    )

    print()
    print(
        f"{result['index']:02d}. "
        f"Expected={result['expected']}"
    )

    print(
        f"    A→B: "
        f"{result['probability_ab']:.4f} "
        f"({result['prediction_ab']})"
    )

    print(
        f"    B→A: "
        f"{result['probability_ba']:.4f} "
        f"({result['prediction_ba']})"
    )

    print(
        f"    Probability difference: "
        f"{result['probability_difference']:.4f}"
    )

    print(
        f"    Prediction changed    : "
        f"{changed}"
    )

    print(
        f"    A: {result['text_a']}"
    )

    print(
        f"    B: {result['text_b']}"
    )

# ---------------------------------------------------------
# Interpretation
# ---------------------------------------------------------

print()
print("=" * 72)
print("INTERPRETATION")
print("=" * 72)

if prediction_consistency == 100.0:

    print(
        "All predictions are order-consistent."
    )

else:

    print(
        "Some predictions change when sentence order is reversed."
    )

if average_probability_difference < 0.05:

    print(
        "Average probability change is low."
    )

elif average_probability_difference < 0.15:

    print(
        "Moderate order sensitivity is present."
    )

else:

    print(
        "Strong order sensitivity is present."
    )

print()
print("=" * 72)