"""
V7.2 Compositional Generalization Benchmark
--------------------------------------------

Evaluation-only diagnostic for the V7.2 semantic pair model.

Tests:
    1. Entity substitution
    2. Relation/action substitution
    3. Context substitution
    4. Full composition
    5. DIFFERENT control pairs

Important:
    - No training
    - No checkpoint modification
    - No protected benchmark modification
    - No training dataset modification
    - No synonym map injected into the model
"""

import sys
from pathlib import Path

import torch


# ============================================================
# PROJECT ROOT / PYTHON PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORTS
# ============================================================

from ai_core.semantic_pair_transformer_v7 import (
    SemanticPairTransformerV7,
)

from learning.dataset.semantic_pair_tokenizer_v7 import (
    SemanticPairTokenizerV7,
)


# ============================================================
# PATHS
# ============================================================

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


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

MAX_SEQUENCE_LENGTH = 256

THRESHOLD = 0.5

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
DROPOUT = 0.1


# ============================================================
# COMPOSITIONAL DIAGNOSTIC DATASET
# ============================================================
#
# label:
#     1 = SAME
#     0 = DIFFERENT
#
# These pairs exist only inside this evaluation script.
# They are NOT added to training data.
# ============================================================

BENCHMARK = [

    # ========================================================
    # CPU / PROCESSOR
    # ========================================================

    {
        "id": "cpu_entity_01",
        "category": "CPU/Processor",
        "type": "ENTITY",
        "sentence_a": "The CPU performs calculations.",
        "sentence_b": "The processor performs calculations.",
        "label": 1,
    },

    {
        "id": "cpu_relation_01",
        "category": "CPU/Processor",
        "type": "RELATION",
        "sentence_a": "The CPU executes instructions.",
        "sentence_b": "The CPU runs program instructions.",
        "label": 1,
    },

    {
        "id": "cpu_context_01",
        "category": "CPU/Processor",
        "type": "CONTEXT",
        "sentence_a": "The CPU handles program operations.",
        "sentence_b": "The CPU executes program tasks.",
        "label": 1,
    },

    {
        "id": "cpu_full_01",
        "category": "CPU/Processor",
        "type": "FULL",
        "sentence_a": "The processor handles program operations.",
        "sentence_b": "The CPU runs program tasks.",
        "label": 1,
    },

    {
        "id": "cpu_diff_01",
        "category": "CPU/Processor",
        "type": "DIFFERENT",
        "sentence_a": "The CPU executes instructions.",
        "sentence_b": "The monitor displays images.",
        "label": 0,
    },

    {
        "id": "cpu_diff_02",
        "category": "CPU/Processor",
        "type": "DIFFERENT",
        "sentence_a": "The processor performs calculations.",
        "sentence_b": "The SSD stores files.",
        "label": 0,
    },


    # ========================================================
    # DISPLAY / MONITOR
    # ========================================================

    {
        "id": "display_entity_01",
        "category": "Display/Monitor",
        "type": "ENTITY",
        "sentence_a": "A monitor shows visual output.",
        "sentence_b": "A display shows visual output.",
        "label": 1,
    },

    {
        "id": "display_relation_01",
        "category": "Display/Monitor",
        "type": "RELATION",
        "sentence_a": "A monitor displays visual output.",
        "sentence_b": "A monitor shows visual information.",
        "label": 1,
    },

    {
        "id": "display_context_01",
        "category": "Display/Monitor",
        "type": "CONTEXT",
        "sentence_a": "The screen displays graphical information.",
        "sentence_b": "The monitor presents graphical information.",
        "label": 1,
    },

    {
        "id": "display_full_01",
        "category": "Display/Monitor",
        "type": "FULL",
        "sentence_a": "A monitor provides visual output.",
        "sentence_b": "A display shows visual information.",
        "label": 1,
    },

    {
        "id": "display_diff_01",
        "category": "Display/Monitor",
        "type": "DIFFERENT",
        "sentence_a": "The monitor displays visual information.",
        "sentence_b": "The keyboard accepts user input.",
        "label": 0,
    },

    {
        "id": "display_diff_02",
        "category": "Display/Monitor",
        "type": "DIFFERENT",
        "sentence_a": "A display shows images.",
        "sentence_b": "RAM stores temporary data.",
        "label": 0,
    },


    # ========================================================
    # RAM / MEMORY
    # ========================================================

    {
        "id": "ram_entity_01",
        "category": "RAM/Memory",
        "type": "ENTITY",
        "sentence_a": "RAM stores data for running programs.",
        "sentence_b": "Memory stores data for running programs.",
        "label": 1,
    },

    {
        "id": "ram_relation_01",
        "category": "RAM/Memory",
        "type": "RELATION",
        "sentence_a": "RAM temporarily holds data.",
        "sentence_b": "RAM temporarily stores data.",
        "label": 1,
    },

    {
        "id": "ram_context_01",
        "category": "RAM/Memory",
        "type": "CONTEXT",
        "sentence_a": "Programs use RAM during execution.",
        "sentence_b": "Applications use memory during execution.",
        "label": 1,
    },

    {
        "id": "ram_full_01",
        "category": "RAM/Memory",
        "type": "FULL",
        "sentence_a": "RAM provides temporary working storage.",
        "sentence_b": "Memory stores data for active applications.",
        "label": 1,
    },

    {
        "id": "ram_diff_01",
        "category": "RAM/Memory",
        "type": "DIFFERENT",
        "sentence_a": "RAM stores temporary data.",
        "sentence_b": "The CPU executes instructions.",
        "label": 0,
    },

    {
        "id": "ram_diff_02",
        "category": "RAM/Memory",
        "type": "DIFFERENT",
        "sentence_a": "Applications use memory during execution.",
        "sentence_b": "The monitor displays visual output.",
        "label": 0,
    },


    # ========================================================
    # KEYBOARD / INPUT
    # ========================================================

    {
        "id": "keyboard_entity_01",
        "category": "Keyboard/Input",
        "type": "ENTITY",
        "sentence_a": "A keyboard provides text input.",
        "sentence_b": "The keyboard provides text input.",
        "label": 1,
    },

    {
        "id": "keyboard_relation_01",
        "category": "Keyboard/Input",
        "type": "RELATION",
        "sentence_a": "A keyboard sends input to the computer.",
        "sentence_b": "A keyboard provides input to the computer.",
        "label": 1,
    },

    {
        "id": "keyboard_context_01",
        "category": "Keyboard/Input",
        "type": "CONTEXT",
        "sentence_a": "Users type information using a keyboard.",
        "sentence_b": "Users enter text using a keyboard.",
        "label": 1,
    },

    {
        "id": "keyboard_full_01",
        "category": "Keyboard/Input",
        "type": "FULL",
        "sentence_a": "A keyboard accepts user input.",
        "sentence_b": "A keyboard allows users to enter text.",
        "label": 1,
    },

    {
        "id": "keyboard_diff_01",
        "category": "Keyboard/Input",
        "type": "DIFFERENT",
        "sentence_a": "The keyboard accepts user input.",
        "sentence_b": "The SSD stores files persistently.",
        "label": 0,
    },

    {
        "id": "keyboard_diff_02",
        "category": "Keyboard/Input",
        "type": "DIFFERENT",
        "sentence_a": "Users enter text using a keyboard.",
        "sentence_b": "The OS manages system resources.",
        "label": 0,
    },


    # ========================================================
    # SSD / STORAGE
    # ========================================================

    {
        "id": "ssd_entity_01",
        "category": "SSD/Storage",
        "type": "ENTITY",
        "sentence_a": "An SSD stores data persistently.",
        "sentence_b": "Solid-state storage stores data persistently.",
        "label": 1,
    },

    {
        "id": "ssd_relation_01",
        "category": "SSD/Storage",
        "type": "RELATION",
        "sentence_a": "An SSD stores files.",
        "sentence_b": "An SSD keeps files.",
        "label": 1,
    },

    {
        "id": "ssd_context_01",
        "category": "SSD/Storage",
        "type": "CONTEXT",
        "sentence_a": "The computer saves files on an SSD.",
        "sentence_b": "The computer stores files on solid-state storage.",
        "label": 1,
    },

    {
        "id": "ssd_full_01",
        "category": "SSD/Storage",
        "type": "FULL",
        "sentence_a": "The SSD provides permanent storage.",
        "sentence_b": "Solid-state storage retains files permanently.",
        "label": 1,
    },

    {
        "id": "ssd_diff_01",
        "category": "SSD/Storage",
        "type": "DIFFERENT",
        "sentence_a": "The SSD stores files.",
        "sentence_b": "The CPU executes instructions.",
        "label": 0,
    },

    {
        "id": "ssd_diff_02",
        "category": "SSD/Storage",
        "type": "DIFFERENT",
        "sentence_a": "Solid-state storage keeps files.",
        "sentence_b": "The keyboard provides input.",
        "label": 0,
    },


    # ========================================================
    # OS / SYSTEM SOFTWARE
    # ========================================================

    {
        "id": "os_entity_01",
        "category": "OS/System Software",
        "type": "ENTITY",
        "sentence_a": "The OS manages system resources.",
        "sentence_b": "System software manages system resources.",
        "label": 1,
    },

    {
        "id": "os_relation_01",
        "category": "OS/System Software",
        "type": "RELATION",
        "sentence_a": "The operating system controls hardware.",
        "sentence_b": "The operating system manages hardware.",
        "label": 1,
    },

    {
        "id": "os_context_01",
        "category": "OS/System Software",
        "type": "CONTEXT",
        "sentence_a": "The OS coordinates hardware and software.",
        "sentence_b": "System software controls hardware and system resources.",
        "label": 1,
    },

    {
        "id": "os_full_01",
        "category": "OS/System Software",
        "type": "FULL",
        "sentence_a": "The operating system manages computer resources.",
        "sentence_b": "System software controls the computer system.",
        "label": 1,
    },

    {
        "id": "os_diff_01",
        "category": "OS/System Software",
        "type": "DIFFERENT",
        "sentence_a": "The OS manages system resources.",
        "sentence_b": "The RAM stores temporary data.",
        "label": 0,
    },

    {
        "id": "os_diff_02",
        "category": "OS/System Software",
        "type": "DIFFERENT",
        "sentence_a": "System software controls hardware.",
        "sentence_b": "The display shows visual output.",
        "label": 0,
    },
]


# ============================================================
# LOAD TOKENIZER
# ============================================================

def load_tokenizer():

    print()
    print("=" * 72)
    print("LOADING TOKENIZER")
    print("=" * 72)

    if not VOCABULARY_FILE.exists():
        raise FileNotFoundError(
            f"Vocabulary file not found:\n{VOCABULARY_FILE}"
        )

    tokenizer = (
        SemanticPairTokenizerV7.build_from_vocabulary_file(
            VOCABULARY_FILE
        )
    )

    vocabulary_size = len(tokenizer.token_to_id)

    print(
        f"Vocabulary size : {vocabulary_size}"
    )

    return tokenizer


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(tokenizer):

    print()
    print("=" * 72)
    print("LOADING V7.2 MODEL")
    print("=" * 72)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model file not found:\n{MODEL_FILE}"
        )

    vocabulary_size = len(tokenizer.token_to_id)

    model = SemanticPairTransformerV7(
        vocab_size=vocabulary_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
        num_segments=2,
    )

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
    )

    # Support both:
    #
    # 1. raw state_dict
    # 2. checkpoint containing model_state_dict

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"Model parameters : {parameter_count:,}"
    )

    print(
        f"Device           : {DEVICE}"
    )

    return model


# ============================================================
# PREDICT ONE PAIR
# ============================================================

def predict_pair(
    tokenizer,
    model,
    sentence_a,
    sentence_b,
):

    encoded = tokenizer.encode_pair(
        sentence_a,
        sentence_b,
        max_length=MAX_SEQUENCE_LENGTH,
    )

    token_ids = torch.tensor(
        [encoded["token_ids"]],
        dtype=torch.long,
        device=DEVICE,
    )

    segment_ids = torch.tensor(
        [encoded["segment_ids"]],
        dtype=torch.long,
        device=DEVICE,
    )

    attention_mask = torch.tensor(
        [encoded["attention_mask"]],
        dtype=torch.long,
        device=DEVICE,
    )

    with torch.no_grad():

        logits = model(
            token_ids,
            segment_ids,
            attention_mask,
        )

        probability_same = (
            torch.sigmoid(logits)
            .item()
        )

    predicted_label = (
        1
        if probability_same >= THRESHOLD
        else 0
    )

    return predicted_label, probability_same


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print("V7.2 COMPOSITIONAL GENERALIZATION BENCHMARK")
    print("=" * 72)

    print()
    print("Mode          : Evaluation Only")
    print(
        "Model         :",
        MODEL_FILE.name,
    )
    print(
        "Protected Eval: semantic_robustness_v7.jsonl"
    )
    print(
        "Device        :",
        DEVICE,
    )

    print()
    print(
        "Important:"
    )
    print(
        "  Protected benchmark is NOT loaded."
    )
    print(
        "  No training is performed."
    )
    print(
        "  No checkpoint is modified."
    )

    tokenizer = load_tokenizer()

    model = load_model(tokenizer)

    # ========================================================
    # EVALUATION
    # ========================================================

    results = []

    total = 0
    correct = 0

    for item in BENCHMARK:

        predicted_label, probability_same = (
            predict_pair(
                tokenizer,
                model,
                item["sentence_a"],
                item["sentence_b"],
            )
        )

        is_correct = (
            predicted_label == item["label"]
        )

        if is_correct:
            correct += 1

        total += 1

        results.append(
            {
                "item": item,
                "predicted": predicted_label,
                "probability_same": probability_same,
                "correct": is_correct,
            }
        )

    # ========================================================
    # OVERALL RESULT
    # ========================================================

    overall_accuracy = (
        correct / total * 100.0
    )

    print()
    print("=" * 72)
    print("OVERALL RESULT")
    print("=" * 72)

    print(
        f"Total pairs : {total}"
    )

    print(
        f"Correct     : {correct}"
    )

    print(
        f"Incorrect   : {total - correct}"
    )

    print(
        f"Accuracy    : {overall_accuracy:.2f}%"
    )

    # ========================================================
    # TYPE ANALYSIS
    # ========================================================

    type_stats = {}

    for result in results:

        test_type = result["item"]["type"]

        if test_type not in type_stats:
            type_stats[test_type] = {
                "total": 0,
                "correct": 0,
            }

        type_stats[test_type]["total"] += 1

        if result["correct"]:
            type_stats[test_type]["correct"] += 1

    print()
    print("=" * 72)
    print("COMPOSITION TYPE RESULTS")
    print("=" * 72)

    for test_type in [
        "ENTITY",
        "RELATION",
        "CONTEXT",
        "FULL",
        "DIFFERENT",
    ]:

        if test_type not in type_stats:
            continue

        stats = type_stats[test_type]

        accuracy = (
            stats["correct"]
            / stats["total"]
            * 100.0
        )

        print(
            f"{test_type:<12} "
            f"{stats['correct']:>2}/"
            f"{stats['total']:<2} "
            f"{accuracy:>7.2f}%"
        )

    # ========================================================
    # CATEGORY ANALYSIS
    # ========================================================

    category_stats = {}

    for result in results:

        category = result["item"]["category"]

        if category not in category_stats:
            category_stats[category] = {
                "total": 0,
                "correct": 0,
            }

        category_stats[category]["total"] += 1

        if result["correct"]:
            category_stats[category]["correct"] += 1

    print()
    print("=" * 72)
    print("CATEGORY RESULTS")
    print("=" * 72)

    for category, stats in category_stats.items():

        accuracy = (
            stats["correct"]
            / stats["total"]
            * 100.0
        )

        print(
            f"{category:<24} "
            f"{stats['correct']:>2}/"
            f"{stats['total']:<2} "
            f"{accuracy:>7.2f}%"
        )

    # ========================================================
    # DETAILED RESULTS
    # ========================================================

    print()
    print("=" * 72)
    print("DETAILED RESULTS")
    print("=" * 72)

    for result in results:

        item = result["item"]

        expected = (
            "SAME"
            if item["label"] == 1
            else "DIFFERENT"
        )

        predicted = (
            "SAME"
            if result["predicted"] == 1
            else "DIFFERENT"
        )

        status = (
            "PASS"
            if result["correct"]
            else "FAIL"
        )

        print()
        print(
            f"[{status}] "
            f"{item['id']} | "
            f"{item['category']} | "
            f"{item['type']}"
        )

        print(
            f"  A: {item['sentence_a']}"
        )

        print(
            f"  B: {item['sentence_b']}"
        )

        print(
            f"  Expected : {expected}"
        )

        print(
            f"  Predicted: {predicted}"
        )

        print(
            f"  P(SAME)  : "
            f"{result['probability_same']:.4f}"
        )

    # ========================================================
    # FAILURE SUMMARY
    # ========================================================

    failures = [
        result
        for result in results
        if not result["correct"]
    ]

    print()
    print("=" * 72)
    print("FAILURE SUMMARY")
    print("=" * 72)

    print(
        f"Total failures : {len(failures)}"
    )

    if len(failures) == 0:

        print(
            "No failures detected."
        )

    else:

        for result in failures:

            item = result["item"]

            expected = (
                "SAME"
                if item["label"] == 1
                else "DIFFERENT"
            )

            predicted = (
                "SAME"
                if result["predicted"] == 1
                else "DIFFERENT"
            )

            print()
            print(
                f"{item['id']} | "
                f"{item['category']} | "
                f"{item['type']}"
            )

            print(
                f"  Expected : {expected}"
            )

            print(
                f"  Predicted: {predicted}"
            )

            print(
                f"  P(SAME)  : "
                f"{result['probability_same']:.4f}"
            )

    # ========================================================
    # DIAGNOSTIC INTERPRETATION
    # ========================================================

    print()
    print("=" * 72)
    print("DIAGNOSTIC INTERPRETATION")
    print("=" * 72)

    if overall_accuracy >= 85.0:

        print(
            "Strong compositional generalization detected."
        )

    elif overall_accuracy >= 70.0:

        print(
            "Moderate compositional generalization detected."
        )

    else:

        print(
            "Weak compositional generalization detected."
        )

    print()
    print(
        "This benchmark is diagnostic only."
    )

    print(
        "No training data was modified."
    )

    print(
        "No protected benchmark was modified."
    )

    print(
        "No model checkpoint was modified."
    )

    print()
    print("=" * 72)
    print("BENCHMARK COMPLETE")
    print("=" * 72)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()