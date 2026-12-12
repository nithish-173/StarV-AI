import json
import sys
from pathlib import Path

import torch

# ------------------------------------------------------------
# Project root
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ------------------------------------------------------------
# Imports
# ------------------------------------------------------------

from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7
from learning.dataset.semantic_pair_tokenizer_v7 import SemanticPairTokenizerV7

# ------------------------------------------------------------
# Files
# ------------------------------------------------------------

CHECKPOINT_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v1_expansion_training.pt"
)

VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v1_expansion_training_vocabulary.json"
)

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

DEVICE = torch.device("cpu")

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 256
DROPOUT = 0.1

# ------------------------------------------------------------
# Controlled-factor benchmark
#
# IMPORTANT:
# This benchmark is evaluation-only.
# Do not modify these examples.
# ------------------------------------------------------------

BENCHMARK = [
    # --------------------------------------------------------
    # Known baseline
    # --------------------------------------------------------

    {
        "id": "known_001",
        "category": "CPU",
        "factor": "KNOWN_BASELINE",
        "sentence_a": "The CPU executes instructions.",
        "sentence_b": "The processor carries out instructions.",
        "label": 1,
    },
    {
        "id": "known_002",
        "category": "DISPLAY",
        "factor": "KNOWN_BASELINE",
        "sentence_a": "The display shows visual information.",
        "sentence_b": "The monitor presents visual information.",
        "label": 1,
    },
    {
        "id": "known_003",
        "category": "RAM",
        "factor": "KNOWN_BASELINE",
        "sentence_a": "RAM temporarily stores data.",
        "sentence_b": "Memory temporarily holds data.",
        "label": 1,
    },
    {
        "id": "known_004",
        "category": "KEYBOARD",
        "factor": "KNOWN_BASELINE",
        "sentence_a": "The keyboard accepts user input.",
        "sentence_b": "The keyboard receives input from the user.",
        "label": 1,
    },
    {
        "id": "known_005",
        "category": "SSD",
        "factor": "KNOWN_BASELINE",
        "sentence_a": "The SSD stores files.",
        "sentence_b": "The storage drive keeps files.",
        "label": 1,
    },
    {
        "id": "known_006",
        "category": "OS",
        "factor": "KNOWN_BASELINE",
        "sentence_a": "The operating system manages hardware.",
        "sentence_b": "System software controls hardware resources.",
        "label": 1,
    },

    # --------------------------------------------------------
    # Unseen entity
    # --------------------------------------------------------

    {
        "id": "entity_001",
        "category": "CPU",
        "factor": "UNSEEN_ENTITY",
        "sentence_a": "The processor executes instructions.",
        "sentence_b": "The CPU carries out instructions.",
        "label": 1,
    },
    {
        "id": "entity_002",
        "category": "DISPLAY",
        "factor": "UNSEEN_ENTITY",
        "sentence_a": "The screen presents visual information.",
        "sentence_b": "The monitor displays visual information.",
        "label": 1,
    },
    {
        "id": "entity_003",
        "category": "RAM",
        "factor": "UNSEEN_ENTITY",
        "sentence_a": "Main memory temporarily holds data.",
        "sentence_b": "RAM temporarily keeps data.",
        "label": 1,
    },
    {
        "id": "entity_004",
        "category": "KEYBOARD",
        "factor": "UNSEEN_ENTITY",
        "sentence_a": "The input device receives user input.",
        "sentence_b": "The keyboard accepts user input.",
        "label": 1,
    },
    {
        "id": "entity_005",
        "category": "SSD",
        "factor": "UNSEEN_ENTITY",
        "sentence_a": "The solid-state drive stores files.",
        "sentence_b": "The SSD keeps files.",
        "label": 1,
    },
    {
        "id": "entity_006",
        "category": "OS",
        "factor": "UNSEEN_ENTITY",
        "sentence_a": "The system software manages hardware.",
        "sentence_b": "The operating system controls hardware resources.",
        "label": 1,
    },

    # --------------------------------------------------------
    # Unseen relation
    # --------------------------------------------------------

    {
        "id": "relation_001",
        "category": "CPU",
        "factor": "UNSEEN_RELATION",
        "sentence_a": "The CPU is responsible for instruction processing.",
        "sentence_b": "The processor handles instruction execution.",
        "label": 1,
    },
    {
        "id": "relation_002",
        "category": "DISPLAY",
        "factor": "UNSEEN_RELATION",
        "sentence_a": "The display provides a visual output.",
        "sentence_b": "The monitor gives visual output.",
        "label": 1,
    },
    {
        "id": "relation_003",
        "category": "RAM",
        "factor": "UNSEEN_RELATION",
        "sentence_a": "RAM provides temporary working storage.",
        "sentence_b": "Memory acts as temporary working storage.",
        "label": 1,
    },
    {
        "id": "relation_004",
        "category": "KEYBOARD",
        "factor": "UNSEEN_RELATION",
        "sentence_a": "The keyboard is used to enter information.",
        "sentence_b": "The input device allows information entry.",
        "label": 1,
    },
    {
        "id": "relation_005",
        "category": "SSD",
        "factor": "UNSEEN_RELATION",
        "sentence_a": "The SSD provides persistent data storage.",
        "sentence_b": "The storage drive maintains data permanently.",
        "label": 1,
    },
    {
        "id": "relation_006",
        "category": "OS",
        "factor": "UNSEEN_RELATION",
        "sentence_a": "The operating system coordinates hardware resources.",
        "sentence_b": "System software coordinates hardware components.",
        "label": 1,
    },

    # --------------------------------------------------------
    # Seen entity + unseen relation
    # --------------------------------------------------------

    {
        "id": "entity_seen_relation_unseen_001",
        "category": "CPU",
        "factor": "SEEN_ENTITY_UNSEEN_RELATION",
        "sentence_a": "The CPU is responsible for instruction execution.",
        "sentence_b": "The processor handles the execution of instructions.",
        "label": 1,
    },
    {
        "id": "entity_seen_relation_unseen_002",
        "category": "DISPLAY",
        "factor": "SEEN_ENTITY_UNSEEN_RELATION",
        "sentence_a": "The display provides visual output.",
        "sentence_b": "The monitor gives visual output.",
        "label": 1,
    },
    {
        "id": "entity_seen_relation_unseen_003",
        "category": "RAM",
        "factor": "SEEN_ENTITY_UNSEEN_RELATION",
        "sentence_a": "RAM provides temporary working storage.",
        "sentence_b": "Memory acts as temporary storage.",
        "label": 1,
    },
    {
        "id": "entity_seen_relation_unseen_004",
        "category": "KEYBOARD",
        "factor": "SEEN_ENTITY_UNSEEN_RELATION",
        "sentence_a": "The keyboard allows information entry.",
        "sentence_b": "The input device is used to enter information.",
        "label": 1,
    },
    {
        "id": "entity_seen_relation_unseen_005",
        "category": "SSD",
        "factor": "SEEN_ENTITY_UNSEEN_RELATION",
        "sentence_a": "The SSD maintains persistent storage.",
        "sentence_b": "The storage drive keeps data permanently.",
        "label": 1,
    },
    {
        "id": "entity_seen_relation_unseen_006",
        "category": "OS",
        "factor": "SEEN_ENTITY_UNSEEN_RELATION",
        "sentence_a": "The operating system coordinates hardware resources.",
        "sentence_b": "System software coordinates hardware components.",
        "label": 1,
    },

    # --------------------------------------------------------
    # Unseen entity + seen relation
    # --------------------------------------------------------

    {
        "id": "entity_unseen_relation_seen_001",
        "category": "CPU",
        "factor": "UNSEEN_ENTITY_SEEN_RELATION",
        "sentence_a": "The processor executes instructions.",
        "sentence_b": "The CPU executes instructions.",
        "label": 1,
    },
    {
        "id": "entity_unseen_relation_seen_002",
        "category": "DISPLAY",
        "factor": "UNSEEN_ENTITY_SEEN_RELATION",
        "sentence_a": "The screen shows visual information.",
        "sentence_b": "The monitor shows visual information.",
        "label": 1,
    },
    {
        "id": "entity_unseen_relation_seen_003",
        "category": "RAM",
        "factor": "UNSEEN_ENTITY_SEEN_RELATION",
        "sentence_a": "Main memory temporarily stores data.",
        "sentence_b": "RAM temporarily stores data.",
        "label": 1,
    },
    {
        "id": "entity_unseen_relation_seen_004",
        "category": "KEYBOARD",
        "factor": "UNSEEN_ENTITY_SEEN_RELATION",
        "sentence_a": "The input device accepts user input.",
        "sentence_b": "The keyboard accepts user input.",
        "label": 1,
    },
    {
        "id": "entity_unseen_relation_seen_005",
        "category": "SSD",
        "factor": "UNSEEN_ENTITY_SEEN_RELATION",
        "sentence_a": "The solid-state drive stores files.",
        "sentence_b": "The SSD stores files.",
        "label": 1,
    },
    {
        "id": "entity_unseen_relation_seen_006",
        "category": "OS",
        "factor": "UNSEEN_ENTITY_SEEN_RELATION",
        "sentence_a": "System software manages hardware.",
        "sentence_b": "The operating system manages hardware.",
        "label": 1,
    },

    # --------------------------------------------------------
    # Both unseen
    # --------------------------------------------------------

    {
        "id": "both_unseen_001",
        "category": "CPU",
        "factor": "BOTH_UNSEEN",
        "sentence_a": "The processing unit handles program instructions.",
        "sentence_b": "The processor performs instruction processing.",
        "label": 1,
    },
    {
        "id": "both_unseen_002",
        "category": "DISPLAY",
        "factor": "BOTH_UNSEEN",
        "sentence_a": "The visual panel produces image output.",
        "sentence_b": "The screen provides visual output.",
        "label": 1,
    },
    {
        "id": "both_unseen_003",
        "category": "RAM",
        "factor": "BOTH_UNSEEN",
        "sentence_a": "Working memory holds temporary information.",
        "sentence_b": "Main memory provides temporary data storage.",
        "label": 1,
    },
    {
        "id": "both_unseen_004",
        "category": "KEYBOARD",
        "factor": "BOTH_UNSEEN",
        "sentence_a": "The typing device enables information entry.",
        "sentence_b": "The input device allows text entry.",
        "label": 1,
    },
    {
        "id": "both_unseen_005",
        "category": "SSD",
        "factor": "BOTH_UNSEEN",
        "sentence_a": "The solid-state storage preserves files.",
        "sentence_b": "The storage device retains data persistently.",
        "label": 1,
    },
    {
        "id": "both_unseen_006",
        "category": "OS",
        "factor": "BOTH_UNSEEN",
        "sentence_a": "The system layer controls hardware resources.",
        "sentence_b": "The operating environment coordinates hardware.",
        "label": 1,
    },

    # --------------------------------------------------------
    # Reversed
    # --------------------------------------------------------

    {
        "id": "reversed_001",
        "category": "CPU",
        "factor": "REVERSED",
        "sentence_a": "The processor executes instructions.",
        "sentence_b": "The CPU executes instructions.",
        "label": 1,
    },
    {
        "id": "reversed_002",
        "category": "DISPLAY",
        "factor": "REVERSED",
        "sentence_a": "The monitor displays visual information.",
        "sentence_b": "The display shows visual information.",
        "label": 1,
    },
    {
        "id": "reversed_003",
        "category": "RAM",
        "factor": "REVERSED",
        "sentence_a": "Memory temporarily stores data.",
        "sentence_b": "RAM temporarily stores data.",
        "label": 1,
    },
    {
        "id": "reversed_004",
        "category": "KEYBOARD",
        "factor": "REVERSED",
        "sentence_a": "The keyboard accepts user input.",
        "sentence_b": "The input device accepts user input.",
        "label": 1,
    },
    {
        "id": "reversed_005",
        "category": "SSD",
        "factor": "REVERSED",
        "sentence_a": "The storage drive stores files.",
        "sentence_b": "The SSD stores files.",
        "label": 1,
    },
    {
        "id": "reversed_006",
        "category": "OS",
        "factor": "REVERSED",
        "sentence_a": "System software manages hardware.",
        "sentence_b": "The operating system manages hardware.",
        "label": 1,
    },

    # --------------------------------------------------------
    # DIFFERENT controls
    # --------------------------------------------------------

    {
        "id": "different_001",
        "category": "CPU",
        "factor": "DIFFERENT_CONTROL",
        "sentence_a": "The CPU executes instructions.",
        "sentence_b": "RAM temporarily stores data.",
        "label": 0,
    },
    {
        "id": "different_002",
        "category": "DISPLAY",
        "factor": "DIFFERENT_CONTROL",
        "sentence_a": "The display presents visual information.",
        "sentence_b": "The keyboard accepts user input.",
        "label": 0,
    },
    {
        "id": "different_003",
        "category": "RAM",
        "factor": "DIFFERENT_CONTROL",
        "sentence_a": "RAM stores temporary data.",
        "sentence_b": "The SSD stores files permanently.",
        "label": 0,
    },
    {
        "id": "different_004",
        "category": "KEYBOARD",
        "factor": "DIFFERENT_CONTROL",
        "sentence_a": "The keyboard receives user input.",
        "sentence_b": "The display shows visual information.",
        "label": 0,
    },
    {
        "id": "different_005",
        "category": "SSD",
        "factor": "DIFFERENT_CONTROL",
        "sentence_a": "The SSD provides persistent storage.",
        "sentence_b": "The CPU processes instructions.",
        "label": 0,
    },
    {
        "id": "different_006",
        "category": "OS",
        "factor": "DIFFERENT_CONTROL",
        "sentence_a": "System software manages hardware.",
        "sentence_b": "The monitor presents visual information.",
        "label": 0,
    },
]

# ------------------------------------------------------------
# Model loading
# ------------------------------------------------------------

def load_vocabulary():
    with open(VOCABULARY_FILE, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    token_to_id = vocabulary["token_to_id"]

    print(f"Vocabulary version: {vocabulary.get('version', 'unknown')}")
    print(f"Vocabulary size: {len(token_to_id)}")

    return vocabulary


def build_tokenizer(vocabulary):
    tokenizer = SemanticPairTokenizerV7()

    tokenizer.token_to_id = vocabulary["token_to_id"]
    tokenizer.id_to_token = {
        int(token_id): token
        for token, token_id in vocabulary["token_to_id"].items()
    }

    return tokenizer


def load_model(vocab_size):
    model = SemanticPairTransformerV7(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
    )

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=DEVICE,
        weights_only=False,
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    return model


# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------

def predict(model, tokenizer, sentence_a, sentence_b):
    encoded = tokenizer.encode_pair(
        sentence_a,
        sentence_b,
        max_length=MAX_SEQUENCE_LENGTH,
    )

    token_ids = torch.tensor(
        encoded["token_ids"],
        dtype=torch.long,
        device=DEVICE,
    ).unsqueeze(0)

    segment_ids = torch.tensor(
        encoded["segment_ids"],
        dtype=torch.long,
        device=DEVICE,
    ).unsqueeze(0)

    attention_mask = torch.tensor(
        encoded["attention_mask"],
        dtype=torch.long,
        device=DEVICE,
    ).unsqueeze(0)

    with torch.no_grad():
        logit = model(
            token_ids,
            segment_ids,
            attention_mask,
        )

        probability = torch.sigmoid(logit).item()

    predicted_label = 1 if probability >= 0.5 else 0

    return predicted_label, probability


# ------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------

def evaluate():
    print("=" * 72)
    print("V1 EXPANSION CONTROLLED-FACTOR EVALUATION")
    print("=" * 72)

    print(f"Checkpoint: {CHECKPOINT_FILE.name}")
    print(f"Vocabulary: {VOCABULARY_FILE.name}")
    print(f"Device: {DEVICE}")
    print(f"Benchmark size: {len(BENCHMARK)}")
    print()

    vocabulary = load_vocabulary()
    tokenizer = build_tokenizer(vocabulary)

    vocab_size = len(vocabulary["token_to_id"])

    model = load_model(vocab_size)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()

    results = []

    for item in BENCHMARK:
        predicted_label, probability = predict(
            model,
            tokenizer,
            item["sentence_a"],
            item["sentence_b"],
        )

        correct = predicted_label == item["label"]

        results.append(
            {
                **item,
                "predicted": predicted_label,
                "probability_same": probability,
                "correct": correct,
            }
        )

    # --------------------------------------------------------
    # Overall
    # --------------------------------------------------------

    total = len(results)
    correct_total = sum(item["correct"] for item in results)

    same_results = [
        item for item in results
        if item["label"] == 1
    ]

    different_results = [
        item for item in results
        if item["label"] == 0
    ]

    same_correct = sum(
        item["correct"]
        for item in same_results
    )

    different_correct = sum(
        item["correct"]
        for item in different_results
    )

    print("-" * 72)
    print("OVERALL")
    print("-" * 72)

    print(
        f"Overall: {correct_total}/{total} = "
        f"{correct_total / total * 100:.2f}%"
    )

    print(
        f"SAME: {same_correct}/{len(same_results)} = "
        f"{same_correct / len(same_results) * 100:.2f}%"
    )

    print(
        f"DIFFERENT: {different_correct}/{len(different_results)} = "
        f"{different_correct / len(different_results) * 100:.2f}%"
    )

    # --------------------------------------------------------
    # Factor evaluation
    # --------------------------------------------------------

    factors = [
        "KNOWN_BASELINE",
        "UNSEEN_ENTITY",
        "UNSEEN_RELATION",
        "SEEN_ENTITY_UNSEEN_RELATION",
        "UNSEEN_ENTITY_SEEN_RELATION",
        "BOTH_UNSEEN",
        "REVERSED",
        "DIFFERENT_CONTROL",
    ]

    print()
    print("-" * 72)
    print("CONTROLLED FACTOR RESULTS")
    print("-" * 72)

    for factor in factors:
        factor_results = [
            item for item in results
            if item["factor"] == factor
        ]

        factor_correct = sum(
            item["correct"]
            for item in factor_results
        )

        factor_total = len(factor_results)

        if factor_total == 0:
            continue

        print(
            f"{factor}: "
            f"{factor_correct}/{factor_total} = "
            f"{factor_correct / factor_total * 100:.2f}%"
        )

    # --------------------------------------------------------
    # Category evaluation
    # --------------------------------------------------------

    categories = [
        "CPU",
        "DISPLAY",
        "RAM",
        "KEYBOARD",
        "SSD",
        "OS",
    ]

    print()
    print("-" * 72)
    print("CATEGORY RESULTS")
    print("-" * 72)

    for category in categories:
        category_results = [
            item for item in results
            if item["category"] == category
        ]

        category_correct = sum(
            item["correct"]
            for item in category_results
        )

        category_total = len(category_results)

        print(
            f"{category}: "
            f"{category_correct}/{category_total} = "
            f"{category_correct / category_total * 100:.2f}%"
        )

    # --------------------------------------------------------
    # Confidence analysis
    # --------------------------------------------------------

    correct_same = [
        item["probability_same"]
        for item in results
        if item["label"] == 1 and item["correct"]
    ]

    failed_same = [
        item["probability_same"]
        for item in results
        if item["label"] == 1 and not item["correct"]
    ]

    correct_different = [
        item["probability_same"]
        for item in results
        if item["label"] == 0 and item["correct"]
    ]

    failed_different = [
        item["probability_same"]
        for item in results
        if item["label"] == 0 and not item["correct"]
    ]

    print()
    print("-" * 72)
    print("CONFIDENCE ANALYSIS")
    print("-" * 72)

    if correct_same:
        print(
            "Correct SAME avg P(SAME): "
            f"{sum(correct_same) / len(correct_same):.4f}"
        )

    if failed_same:
        print(
            "Failed SAME avg P(SAME): "
            f"{sum(failed_same) / len(failed_same):.4f}"
        )

    if correct_different:
        print(
            "Correct DIFFERENT avg P(SAME): "
            f"{sum(correct_different) / len(correct_different):.4f}"
        )

    if failed_different:
        print(
            "Failed DIFFERENT avg P(SAME): "
            f"{sum(failed_different) / len(failed_different):.4f}"
        )

    # --------------------------------------------------------
    # Failure analysis
    # --------------------------------------------------------

    failures = [
        item for item in results
        if not item["correct"]
    ]

    print()
    print("-" * 72)
    print(f"FAILURES ({len(failures)})")
    print("-" * 72)

    if not failures:
        print("No failures.")
    else:
        for item in failures:
            expected = (
                "SAME"
                if item["label"] == 1
                else "DIFFERENT"
            )

            predicted = (
                "SAME"
                if item["predicted"] == 1
                else "DIFFERENT"
            )

            print()
            print(f"[{item['id']}]")
            print(f"Category: {item['category']}")
            print(f"Factor: {item['factor']}")
            print(f"Expected: {expected}")
            print(f"Predicted: {predicted}")

            print(
                f"P(SAME): "
                f"{item['probability_same']:.4f}"
            )

            print(f"A: {item['sentence_a']}")
            print(f"B: {item['sentence_b']}")

    # --------------------------------------------------------
    # Final status
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("V1 EXPANSION CONTROLLED-FACTOR EVALUATION COMPLETE")
    print("=" * 72)
    print()

    print("Evaluation-only: YES")
    print("Training performed: NO")
    print("Checkpoint modified: NO")
    print("Protected benchmark modified: NO")

    print("=" * 72)


if __name__ == "__main__":
    evaluate()