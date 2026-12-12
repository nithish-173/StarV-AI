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
# Actual V7 representation + classifier inspection
# ---------------------------------------------------------

def analyze_pair(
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

    batch_size, sequence_length = input_ids.shape

    position_ids = torch.arange(
        sequence_length,
        device=DEVICE
    ).unsqueeze(0).expand(
        batch_size,
        -1
    )

    with torch.no_grad():

        # ---------------------------------------------
        # Same representation path as model.forward()
        # ---------------------------------------------

        token_emb = model.token_embedding(
            input_ids
        )

        position_emb = model.position_embedding(
            position_ids
        )

        segment_emb = model.segment_embedding(
            segment_ids
        )

        x = (
            token_emb
            + position_emb
            + segment_emb
        )

        padding_mask = (
            attention_mask == 0
        )

        x = model.encoder(
            x,
            src_key_padding_mask=padding_mask
        )

        x = model.layer_norm(x)

        # V7 pooling
        pooled = x[:, 0, :]

        # ---------------------------------------------
        # Classifier hidden representation
        # ---------------------------------------------

        classifier_linear_1 = (
            model.classifier[0]
        )

        classifier_activation = (
            model.classifier[1]
        )

        classifier_linear_2 = (
            model.classifier[3]
        )

        hidden = classifier_linear_1(
            pooled
        )

        hidden = classifier_activation(
            hidden
        )

        logits = classifier_linear_2(
            hidden
        ).squeeze(-1)

        probability = torch.sigmoid(
            logits
        )

    return {
        "pooled": pooled.squeeze(0),
        "classifier_hidden": hidden.squeeze(0),
        "logit": logits.item(),
        "probability": probability.item(),
    }


# ---------------------------------------------------------
# Load benchmark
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
# Analysis
# ---------------------------------------------------------

results = []

with torch.no_grad():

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

        analysis = analyze_pair(
            text_a,
            text_b
        )

        predicted = (
            "SAME"
            if analysis["probability"] >= 0.5
            else "DIFFERENT"
        )

        correct = (
            predicted == expected
        )

        results.append(
            {
                "index": index,
                "expected": expected,
                "predicted": predicted,
                "correct": correct,
                "logit": analysis["logit"],
                "probability": analysis["probability"],
                "pooled": analysis["pooled"],
                "classifier_hidden": analysis[
                    "classifier_hidden"
                ],
                "text_a": text_a,
                "text_b": text_b,
            }
        )

# ---------------------------------------------------------
# Groups
# ---------------------------------------------------------

correct_same = [
    r for r in results
    if r["expected"] == "SAME"
    and r["correct"]
]

failed_same = [
    r for r in results
    if r["expected"] == "SAME"
    and not r["correct"]
]

correct_different = [
    r for r in results
    if r["expected"] == "DIFFERENT"
    and r["correct"]
]

failed_different = [
    r for r in results
    if r["expected"] == "DIFFERENT"
    and not r["correct"]
]

# ---------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------

def average(values):

    if not values:
        return 0.0

    return sum(values) / len(values)


def min_value(values):

    if not values:
        return 0.0

    return min(values)


def max_value(values):

    if not values:
        return 0.0

    return max(values)


def group_probability_stats(group):

    values = [
        r["probability"]
        for r in group
    ]

    return {
        "average": average(values),
        "minimum": min_value(values),
        "maximum": max_value(values),
    }


# ---------------------------------------------------------
# Probability statistics
# ---------------------------------------------------------

same_correct_stats = group_probability_stats(
    correct_same
)

same_failed_stats = group_probability_stats(
    failed_same
)

different_correct_stats = group_probability_stats(
    correct_different
)

different_failed_stats = group_probability_stats(
    failed_different
)

# ---------------------------------------------------------
# Representation norms
# ---------------------------------------------------------

def representation_norms(group):

    values = []

    for result in group:

        norm = torch.norm(
            result["pooled"]
        ).item()

        values.append(norm)

    return values


same_correct_norms = representation_norms(
    correct_same
)

same_failed_norms = representation_norms(
    failed_same
)

different_correct_norms = representation_norms(
    correct_different
)

# ---------------------------------------------------------
# Report
# ---------------------------------------------------------

print()
print("=" * 72)
print("V7.2 ACTUAL CLASSIFIER ANALYSIS")
print("=" * 72)

print()
print("This analysis follows the actual V7 forward path.")
print("No model weights were modified.")
print("Protected benchmark was not modified.")

# ---------------------------------------------------------
# Group summary
# ---------------------------------------------------------

print()
print("=" * 72)
print("CLASSIFICATION GROUPS")
print("=" * 72)

print()
print(
    f"Correct SAME      : {len(correct_same)}"
)

print(
    f"Failed SAME       : {len(failed_same)}"
)

print(
    f"Correct DIFFERENT : {len(correct_different)}"
)

print(
    f"Failed DIFFERENT  : {len(failed_different)}"
)

# ---------------------------------------------------------
# Probability analysis
# ---------------------------------------------------------

print()
print("=" * 72)
print("PROBABILITY ANALYSIS")
print("=" * 72)

print()
print("Correct SAME")

print(
    f"  Average : {same_correct_stats['average']:.4f}"
)

print(
    f"  Minimum : {same_correct_stats['minimum']:.4f}"
)

print(
    f"  Maximum : {same_correct_stats['maximum']:.4f}"
)

print()
print("Failed SAME")

print(
    f"  Average : {same_failed_stats['average']:.4f}"
)

print(
    f"  Minimum : {same_failed_stats['minimum']:.4f}"
)

print(
    f"  Maximum : {same_failed_stats['maximum']:.4f}"
)

print()
print("Correct DIFFERENT")

print(
    f"  Average : {different_correct_stats['average']:.4f}"
)

print(
    f"  Minimum : {different_correct_stats['minimum']:.4f}"
)

print(
    f"  Maximum : {different_correct_stats['maximum']:.4f}"
)

print()
print("Failed DIFFERENT")

print(
    f"  Average : {different_failed_stats['average']:.4f}"
)

print(
    f"  Minimum : {different_failed_stats['minimum']:.4f}"
)

print(
    f"  Maximum : {different_failed_stats['maximum']:.4f}"
)

# ---------------------------------------------------------
# Pooled representation norms
# ---------------------------------------------------------

print()
print("=" * 72)
print("POOLED REPRESENTATION NORMS")
print("=" * 72)

print()

print(
    f"Correct SAME average norm      : "
    f"{average(same_correct_norms):.4f}"
)

print(
    f"Failed SAME average norm       : "
    f"{average(same_failed_norms):.4f}"
)

print(
    f"Correct DIFFERENT average norm : "
    f"{average(different_correct_norms):.4f}"
)

# ---------------------------------------------------------
# Failed SAME details
# ---------------------------------------------------------

print()
print("=" * 72)
print("FAILED SAME — ACTUAL CLASSIFIER SCORES")
print("=" * 72)

for result in failed_same:

    print()
    print(
        f"{result['index']:02d}. "
        f"Logit={result['logit']:.4f} | "
        f"Probability={result['probability']:.4f}"
    )

    print(
        f"    A: {result['text_a']}"
    )

    print(
        f"    B: {result['text_b']}"
    )

# ---------------------------------------------------------
# Correct SAME details
# ---------------------------------------------------------

print()
print("=" * 72)
print("CORRECT SAME — ACTUAL CLASSIFIER SCORES")
print("=" * 72)

for result in correct_same:

    print(
        f"{result['index']:02d}. "
        f"Logit={result['logit']:.4f} | "
        f"Probability={result['probability']:.4f}"
    )

    print(
        f"    A: {result['text_a']}"
    )

    print(
        f"    B: {result['text_b']}"
    )

# ---------------------------------------------------------
# Correct DIFFERENT details
# ---------------------------------------------------------

print()
print("=" * 72)
print("CORRECT DIFFERENT — ACTUAL CLASSIFIER SCORES")
print("=" * 72)

for result in correct_different:

    print(
        f"{result['index']:02d}. "
        f"Logit={result['logit']:.4f} | "
        f"Probability={result['probability']:.4f}"
    )

    print(
        f"    A: {result['text_a']}"
    )

    print(
        f"    B: {result['text_b']}"
    )

print()
print("=" * 72)