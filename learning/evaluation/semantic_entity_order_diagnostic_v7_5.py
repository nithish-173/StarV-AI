import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7
from learning.dataset.semantic_pair_tokenizer_v7 import SemanticPairTokenizerV7


# ============================================================
# FILES
# ============================================================

CHECKPOINT_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_5.pt"
)

VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_5_vocabulary.json"
)


# ============================================================
# MODEL CONFIG
# ============================================================

DEVICE = torch.device("cpu")

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 256
DROPOUT = 0.1


# ============================================================
# DIAGNOSTIC DATASET
#
# Evaluation only.
# NOT used for training.
# ============================================================

DIAGNOSTIC = [

    # --------------------------------------------------------
    # ENTITY EQUIVALENCE
    # --------------------------------------------------------

    {
        "id": "entity_01",
        "group": "ENTITY_EQUIVALENCE",
        "category": "CPU",
        "sentence_a": "The CPU executes instructions.",
        "sentence_b": "The processor executes instructions.",
        "label": 1,
    },
    {
        "id": "entity_02",
        "group": "ENTITY_EQUIVALENCE",
        "category": "CPU",
        "sentence_a": "The processor carries out instructions.",
        "sentence_b": "The CPU carries out instructions.",
        "label": 1,
    },
    {
        "id": "entity_03",
        "group": "ENTITY_EQUIVALENCE",
        "category": "RAM",
        "sentence_a": "RAM temporarily stores data.",
        "sentence_b": "Memory temporarily stores data.",
        "label": 1,
    },
    {
        "id": "entity_04",
        "group": "ENTITY_EQUIVALENCE",
        "category": "RAM",
        "sentence_a": "Memory temporarily holds data.",
        "sentence_b": "RAM temporarily holds data.",
        "label": 1,
    },
    {
        "id": "entity_05",
        "group": "ENTITY_EQUIVALENCE",
        "category": "SSD",
        "sentence_a": "The SSD stores files.",
        "sentence_b": "The storage drive stores files.",
        "label": 1,
    },
    {
        "id": "entity_06",
        "group": "ENTITY_EQUIVALENCE",
        "category": "OS",
        "sentence_a": "The operating system manages hardware.",
        "sentence_b": "System software manages hardware.",
        "label": 1,
    },

    # --------------------------------------------------------
    # ORDER INVARIANCE
    # Same pair, opposite sentence order
    # --------------------------------------------------------

    {
        "id": "order_01",
        "group": "ORDER_INVARIANCE",
        "category": "CPU",
        "sentence_a": "The CPU executes instructions.",
        "sentence_b": "The processor executes instructions.",
        "label": 1,
    },
    {
        "id": "order_02",
        "group": "ORDER_INVARIANCE",
        "category": "CPU",
        "sentence_a": "The processor executes instructions.",
        "sentence_b": "The CPU executes instructions.",
        "label": 1,
    },
    {
        "id": "order_03",
        "group": "ORDER_INVARIANCE",
        "category": "RAM",
        "sentence_a": "RAM temporarily stores data.",
        "sentence_b": "Memory temporarily stores data.",
        "label": 1,
    },
    {
        "id": "order_04",
        "group": "ORDER_INVARIANCE",
        "category": "RAM",
        "sentence_a": "Memory temporarily stores data.",
        "sentence_b": "RAM temporarily stores data.",
        "label": 1,
    },
    {
        "id": "order_05",
        "group": "ORDER_INVARIANCE",
        "category": "SSD",
        "sentence_a": "The SSD stores files.",
        "sentence_b": "The storage drive stores files.",
        "label": 1,
    },
    {
        "id": "order_06",
        "group": "ORDER_INVARIANCE",
        "category": "SSD",
        "sentence_a": "The storage drive stores files.",
        "sentence_b": "The SSD stores files.",
        "label": 1,
    },

    # --------------------------------------------------------
    # RAM FOCUSED
    # --------------------------------------------------------

    {
        "id": "ram_01",
        "group": "RAM_FOCUSED",
        "category": "RAM",
        "sentence_a": "RAM temporarily stores data.",
        "sentence_b": "Memory temporarily holds data.",
        "label": 1,
    },
    {
        "id": "ram_02",
        "group": "RAM_FOCUSED",
        "category": "RAM",
        "sentence_a": "Main memory temporarily holds information.",
        "sentence_b": "RAM temporarily stores information.",
        "label": 1,
    },
    {
        "id": "ram_03",
        "group": "RAM_FOCUSED",
        "category": "RAM",
        "sentence_a": "RAM provides temporary storage.",
        "sentence_b": "Memory provides temporary storage.",
        "label": 1,
    },
    {
        "id": "ram_04",
        "group": "RAM_FOCUSED",
        "category": "RAM",
        "sentence_a": "Working memory temporarily stores information.",
        "sentence_b": "RAM temporarily keeps information.",
        "label": 1,
    },
    {
        "id": "ram_05",
        "group": "RAM_FOCUSED",
        "category": "RAM",
        "sentence_a": "RAM holds data while programs are running.",
        "sentence_b": "Main memory keeps data while programs execute.",
        "label": 1,
    },
    {
        "id": "ram_06",
        "group": "RAM_FOCUSED",
        "category": "RAM",
        "sentence_a": "RAM temporarily holds program data.",
        "sentence_b": "Memory temporarily stores program data.",
        "label": 1,
    },

    # --------------------------------------------------------
    # OS FOCUSED
    # --------------------------------------------------------

    {
        "id": "os_01",
        "group": "OS_FOCUSED",
        "category": "OS",
        "sentence_a": "The operating system manages hardware.",
        "sentence_b": "System software manages hardware.",
        "label": 1,
    },
    {
        "id": "os_02",
        "group": "OS_FOCUSED",
        "category": "OS",
        "sentence_a": "System software controls hardware resources.",
        "sentence_b": "The operating system controls hardware resources.",
        "label": 1,
    },
    {
        "id": "os_03",
        "group": "OS_FOCUSED",
        "category": "OS",
        "sentence_a": "The operating system coordinates hardware.",
        "sentence_b": "System software coordinates hardware.",
        "label": 1,
    },
    {
        "id": "os_04",
        "group": "OS_FOCUSED",
        "category": "OS",
        "sentence_a": "The OS manages computer hardware.",
        "sentence_b": "System software manages computer hardware.",
        "label": 1,
    },
    {
        "id": "os_05",
        "group": "OS_FOCUSED",
        "category": "OS",
        "sentence_a": "The operating system controls hardware devices.",
        "sentence_b": "System software controls hardware devices.",
        "label": 1,
    },
    {
        "id": "os_06",
        "group": "OS_FOCUSED",
        "category": "OS",
        "sentence_a": "System software coordinates hardware resources.",
        "sentence_b": "The operating system coordinates hardware resources.",
        "label": 1,
    },

    # --------------------------------------------------------
    # DIFFERENT CROSS-CATEGORY
    # --------------------------------------------------------

    {
        "id": "different_01",
        "group": "DIFFERENT_CROSS_CATEGORY",
        "category": "CPU_RAM",
        "sentence_a": "The CPU executes instructions.",
        "sentence_b": "RAM temporarily stores data.",
        "label": 0,
    },
    {
        "id": "different_02",
        "group": "DIFFERENT_CROSS_CATEGORY",
        "category": "DISPLAY_KEYBOARD",
        "sentence_a": "The display presents visual information.",
        "sentence_b": "The keyboard accepts user input.",
        "label": 0,
    },
    {
        "id": "different_03",
        "group": "DIFFERENT_CROSS_CATEGORY",
        "category": "RAM_SSD",
        "sentence_a": "RAM temporarily stores data.",
        "sentence_b": "The SSD stores files permanently.",
        "label": 0,
    },
    {
        "id": "different_04",
        "group": "DIFFERENT_CROSS_CATEGORY",
        "category": "OS_DISPLAY",
        "sentence_a": "System software manages hardware.",
        "sentence_b": "The monitor presents visual information.",
        "label": 0,
    },
    {
        "id": "different_05",
        "group": "DIFFERENT_CROSS_CATEGORY",
        "category": "CPU_SSD",
        "sentence_a": "The processor executes instructions.",
        "sentence_b": "The SSD stores files.",
        "label": 0,
    },
    {
        "id": "different_06",
        "group": "DIFFERENT_CROSS_CATEGORY",
        "category": "KEYBOARD_OS",
        "sentence_a": "The keyboard accepts user input.",
        "sentence_b": "The operating system manages hardware.",
        "label": 0,
    },
]


# ============================================================
# LOAD VOCABULARY
# ============================================================

def load_vocabulary():
    with open(VOCABULARY_FILE, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    return vocabulary


# ============================================================
# BUILD TOKENIZER
# ============================================================

def build_tokenizer(vocabulary):
    tokenizer = SemanticPairTokenizerV7()

    tokenizer.token_to_id = vocabulary["token_to_id"]

    tokenizer.id_to_token = {
        int(token_id): token
        for token, token_id in vocabulary["token_to_id"].items()
    }

    return tokenizer


# ============================================================
# LOAD MODEL
# ============================================================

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


# ============================================================
# PREDICT
# ============================================================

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

    predicted = 1 if probability >= 0.5 else 0

    return predicted, probability


# ============================================================
# EVALUATION
# ============================================================

def evaluate():
    print("=" * 72)
    print("V7.5 ENTITY + ORDER DIAGNOSTIC")
    print("=" * 72)

    vocabulary = load_vocabulary()
    tokenizer = build_tokenizer(vocabulary)

    vocab_size = len(vocabulary["token_to_id"])

    model = load_model(vocab_size)

    print(f"Checkpoint: {CHECKPOINT_FILE.name}")
    print(f"Vocabulary: {VOCABULARY_FILE.name}")
    print(f"Vocabulary size: {vocab_size}")
    print(
        f"Model parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )
    print(f"Diagnostic pairs: {len(DIAGNOSTIC)}")
    print()

    results = []

    for item in DIAGNOSTIC:
        predicted, probability = predict(
            model,
            tokenizer,
            item["sentence_a"],
            item["sentence_b"],
        )

        correct = predicted == item["label"]

        results.append(
            {
                **item,
                "predicted": predicted,
                "probability_same": probability,
                "correct": correct,
            }
        )

    # ========================================================
    # GROUP RESULTS
    # ========================================================

    groups = [
        "ENTITY_EQUIVALENCE",
        "ORDER_INVARIANCE",
        "RAM_FOCUSED",
        "OS_FOCUSED",
        "DIFFERENT_CROSS_CATEGORY",
    ]

    print("-" * 72)
    print("GROUP RESULTS")
    print("-" * 72)

    for group in groups:
        group_results = [
            item for item in results
            if item["group"] == group
        ]

        correct = sum(
            item["correct"]
            for item in group_results
        )

        total = len(group_results)

        print(
            f"{group}: "
            f"{correct}/{total} = "
            f"{correct / total * 100:.2f}%"
        )

    # ========================================================
    # OVERALL
    # ========================================================

    correct_total = sum(
        item["correct"]
        for item in results
    )

    print()
    print("-" * 72)
    print("OVERALL")
    print("-" * 72)

    print(
        f"{correct_total}/{len(results)} = "
        f"{correct_total / len(results) * 100:.2f}%"
    )

    # ========================================================
    # FAILURES
    # ========================================================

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
        print(f"Group: {item['group']}")
        print(f"Category: {item['category']}")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")
        print(
            f"P(SAME): "
            f"{item['probability_same']:.4f}"
        )
        print(f"A: {item['sentence_a']}")
        print(f"B: {item['sentence_b']}")

    # ========================================================
    # CONFIDENCE
    # ========================================================

    correct_same = [
        item["probability_same"]
        for item in results
        if item["label"] == 1
        and item["correct"]
    ]

    failed_same = [
        item["probability_same"]
        for item in results
        if item["label"] == 1
        and not item["correct"]
    ]

    correct_different = [
        item["probability_same"]
        for item in results
        if item["label"] == 0
        and item["correct"]
    ]

    failed_different = [
        item["probability_same"]
        for item in results
        if item["label"] == 0
        and not item["correct"]
    ]

    print()
    print("-" * 72)
    print("CONFIDENCE")
    print("-" * 72)

    if correct_same:
        print(
            f"Correct SAME avg P(SAME): "
            f"{sum(correct_same) / len(correct_same):.4f}"
        )

    if failed_same:
        print(
            f"Failed SAME avg P(SAME): "
            f"{sum(failed_same) / len(failed_same):.4f}"
        )

    if correct_different:
        print(
            f"Correct DIFFERENT avg P(SAME): "
            f"{sum(correct_different) / len(correct_different):.4f}"
        )

    if failed_different:
        print(
            f"Failed DIFFERENT avg P(SAME): "
            f"{sum(failed_different) / len(failed_different):.4f}"
        )

    # ========================================================
    # SAFETY
    # ========================================================

    print()
    print("=" * 72)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 72)
    print("Training performed: NO")
    print("Checkpoint modified: NO")
    print("Protected benchmark modified: NO")
    print("=" * 72)


if __name__ == "__main__":
    evaluate()