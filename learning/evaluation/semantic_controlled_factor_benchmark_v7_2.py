"""
Controlled Factor Isolation Benchmark for Semantic Pair Transformer V7.2

Purpose:
    Diagnose whether V7.2's semantic weakness comes from:
        1. Entity substitution
        2. Relation substitution
        3. Context changes
        4. Full compositional changes
        5. Pair-order sensitivity

Important:
    - Evaluation only
    - No training
    - No checkpoint modification
    - Does NOT modify the protected robustness benchmark
    - No synonym dictionary
    - No threshold tuning

Model:
    ai_core/semantic_pair_transformer_v7_2.pt

Tokenizer vocabulary:
    ai_core/semantic_pair_transformer_v7_2_vocabulary.json
"""

import sys
from pathlib import Path

import torch


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORTS
# ============================================================

from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7
from learning.dataset.semantic_pair_tokenizer_v7 import SemanticPairTokenizerV7


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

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

MAX_SEQUENCE_LENGTH = 256


# ============================================================
# CONTROLLED BENCHMARK
# ============================================================
#
# Categories:
#   CPU
#   Display
#   RAM
#   Keyboard
#   SSD
#   OS
#
# Factors:
#   KNOWN
#   ENTITY
#   RELATION
#   ENTITY_SEEN_RELATION_UNSEEN
#   ENTITY_UNSEEN_RELATION_SEEN
#   BOTH_UNSEEN
#   REVERSED
#   DIFFERENT
#
# label:
#   1 = SAME
#   0 = DIFFERENT
#
# The benchmark intentionally uses wording that was not used
# as a direct pair in the protected robustness benchmark.
#
# No synonym dictionary is used by the model or benchmark.
# ============================================================

BENCHMARK = [

    # ========================================================
    # CPU / PROCESSOR
    # ========================================================

    {
        "id": "cpu_known_01",
        "category": "CPU/Processor",
        "factor": "KNOWN",
        "sentence_a": "The CPU performs calculations.",
        "sentence_b": "The processor performs calculations.",
        "label": 1,
    },
    {
        "id": "cpu_entity_01",
        "category": "CPU/Processor",
        "factor": "ENTITY",
        "sentence_a": "The CPU performs calculations.",
        "sentence_b": "The processor carries out calculations.",
        "label": 1,
    },
    {
        "id": "cpu_relation_01",
        "category": "CPU/Processor",
        "factor": "RELATION",
        "sentence_a": "The CPU executes instructions.",
        "sentence_b": "The CPU carries out program commands.",
        "label": 1,
    },
    {
        "id": "cpu_seen_entity_unseen_relation_01",
        "category": "CPU/Processor",
        "factor": "ENTITY_SEEN_RELATION_UNSEEN",
        "sentence_a": "The CPU performs calculations.",
        "sentence_b": "The processor handles numerical operations.",
        "label": 1,
    },
    {
        "id": "cpu_unseen_entity_seen_relation_01",
        "category": "CPU/Processor",
        "factor": "ENTITY_UNSEEN_RELATION_SEEN",
        "sentence_a": "The central processor performs calculations.",
        "sentence_b": "The CPU performs calculations.",
        "label": 1,
    },
    {
        "id": "cpu_both_unseen_01",
        "category": "CPU/Processor",
        "factor": "BOTH_UNSEEN",
        "sentence_a": "The CPU carries out computational work.",
        "sentence_b": "The processor handles computational tasks.",
        "label": 1,
    },
    {
        "id": "cpu_reversed_01",
        "category": "CPU/Processor",
        "factor": "REVERSED",
        "sentence_a": "The processor carries out calculations.",
        "sentence_b": "The CPU performs calculations.",
        "label": 1,
    },

    # ========================================================
    # DISPLAY / MONITOR
    # ========================================================

    {
        "id": "display_known_01",
        "category": "Display/Monitor",
        "factor": "KNOWN",
        "sentence_a": "The display presents images.",
        "sentence_b": "The monitor shows images.",
        "label": 1,
    },
    {
        "id": "display_entity_01",
        "category": "Display/Monitor",
        "factor": "ENTITY",
        "sentence_a": "A monitor shows visual output.",
        "sentence_b": "A display shows visual output.",
        "label": 1,
    },
    {
        "id": "display_relation_01",
        "category": "Display/Monitor",
        "factor": "RELATION",
        "sentence_a": "A monitor displays visual output.",
        "sentence_b": "A monitor presents visual information.",
        "label": 1,
    },
    {
        "id": "display_seen_entity_unseen_relation_01",
        "category": "Display/Monitor",
        "factor": "ENTITY_SEEN_RELATION_UNSEEN",
        "sentence_a": "The display presents images.",
        "sentence_b": "The monitor produces visible output.",
        "label": 1,
    },
    {
        "id": "display_unseen_entity_seen_relation_01",
        "category": "Display/Monitor",
        "factor": "ENTITY_UNSEEN_RELATION_SEEN",
        "sentence_a": "The screen presents images.",
        "sentence_b": "The monitor presents images.",
        "label": 1,
    },
    {
        "id": "display_both_unseen_01",
        "category": "Display/Monitor",
        "factor": "BOTH_UNSEEN",
        "sentence_a": "The screen produces visual information.",
        "sentence_b": "The monitor provides visible output.",
        "label": 1,
    },
    {
        "id": "display_reversed_01",
        "category": "Display/Monitor",
        "factor": "REVERSED",
        "sentence_a": "The monitor shows visual output.",
        "sentence_b": "The display presents visual output.",
        "label": 1,
    },

    # ========================================================
    # RAM / MEMORY
    # ========================================================

    {
        "id": "ram_known_01",
        "category": "RAM/Memory",
        "factor": "KNOWN",
        "sentence_a": "RAM stores data for active programs.",
        "sentence_b": "Memory stores data for running applications.",
        "label": 1,
    },
    {
        "id": "ram_entity_01",
        "category": "RAM/Memory",
        "factor": "ENTITY",
        "sentence_a": "RAM temporarily stores data.",
        "sentence_b": "Memory temporarily stores data.",
        "label": 1,
    },
    {
        "id": "ram_relation_01",
        "category": "RAM/Memory",
        "factor": "RELATION",
        "sentence_a": "RAM provides temporary storage.",
        "sentence_b": "RAM holds temporary working data.",
        "label": 1,
    },
    {
        "id": "ram_seen_entity_unseen_relation_01",
        "category": "RAM/Memory",
        "factor": "ENTITY_SEEN_RELATION_UNSEEN",
        "sentence_a": "RAM stores temporary data.",
        "sentence_b": "Memory keeps information available for active tasks.",
        "label": 1,
    },
    {
        "id": "ram_unseen_entity_seen_relation_01",
        "category": "RAM/Memory",
        "factor": "ENTITY_UNSEEN_RELATION_SEEN",
        "sentence_a": "The computer's main memory stores temporary data.",
        "sentence_b": "RAM stores temporary data.",
        "label": 1,
    },
    {
        "id": "ram_both_unseen_01",
        "category": "RAM/Memory",
        "factor": "BOTH_UNSEEN",
        "sentence_a": "RAM keeps information available during execution.",
        "sentence_b": "Memory maintains data needed by active tasks.",
        "label": 1,
    },
    {
        "id": "ram_reversed_01",
        "category": "RAM/Memory",
        "factor": "REVERSED",
        "sentence_a": "Memory stores data for running applications.",
        "sentence_b": "RAM stores data for active programs.",
        "label": 1,
    },

    # ========================================================
    # KEYBOARD / INPUT
    # ========================================================

    {
        "id": "keyboard_known_01",
        "category": "Keyboard/Input",
        "factor": "KNOWN",
        "sentence_a": "The keyboard accepts user input.",
        "sentence_b": "The keyboard receives information from the user.",
        "label": 1,
    },
    {
        "id": "keyboard_entity_01",
        "category": "Keyboard/Input",
        "factor": "ENTITY",
        "sentence_a": "The keyboard accepts input.",
        "sentence_b": "The input device accepts input.",
        "label": 1,
    },
    {
        "id": "keyboard_relation_01",
        "category": "Keyboard/Input",
        "factor": "RELATION",
        "sentence_a": "Users enter text with a keyboard.",
        "sentence_b": "A keyboard allows users to type text.",
        "label": 1,
    },
    {
        "id": "keyboard_seen_entity_unseen_relation_01",
        "category": "Keyboard/Input",
        "factor": "ENTITY_SEEN_RELATION_UNSEEN",
        "sentence_a": "The keyboard accepts user input.",
        "sentence_b": "The input device captures information from the user.",
        "label": 1,
    },
    {
        "id": "keyboard_unseen_entity_seen_relation_01",
        "category": "Keyboard/Input",
        "factor": "ENTITY_UNSEEN_RELATION_SEEN",
        "sentence_a": "The typing device accepts user input.",
        "sentence_b": "The keyboard accepts user input.",
        "label": 1,
    },
    {
        "id": "keyboard_both_unseen_01",
        "category": "Keyboard/Input",
        "factor": "BOTH_UNSEEN",
        "sentence_a": "The keyboard captures commands from the user.",
        "sentence_b": "The input device receives commands from the operator.",
        "label": 1,
    },
    {
        "id": "keyboard_reversed_01",
        "category": "Keyboard/Input",
        "factor": "REVERSED",
        "sentence_a": "The keyboard allows users to type text.",
        "sentence_b": "Users enter text with a keyboard.",
        "label": 1,
    },

    # ========================================================
    # SSD / STORAGE
    # ========================================================

    {
        "id": "ssd_known_01",
        "category": "SSD/Storage",
        "factor": "KNOWN",
        "sentence_a": "An SSD stores files persistently.",
        "sentence_b": "Solid-state storage keeps files after shutdown.",
        "label": 1,
    },
    {
        "id": "ssd_entity_01",
        "category": "SSD/Storage",
        "factor": "ENTITY",
        "sentence_a": "An SSD stores data permanently.",
        "sentence_b": "Solid-state storage stores data permanently.",
        "label": 1,
    },
    {
        "id": "ssd_relation_01",
        "category": "SSD/Storage",
        "factor": "RELATION",
        "sentence_a": "An SSD stores files persistently.",
        "sentence_b": "An SSD retains files after shutdown.",
        "label": 1,
    },
    {
        "id": "ssd_seen_entity_unseen_relation_01",
        "category": "SSD/Storage",
        "factor": "ENTITY_SEEN_RELATION_UNSEEN",
        "sentence_a": "An SSD stores files.",
        "sentence_b": "Solid-state storage preserves files after shutdown.",
        "label": 1,
    },
    {
        "id": "ssd_unseen_entity_seen_relation_01",
        "category": "SSD/Storage",
        "factor": "ENTITY_UNSEEN_RELATION_SEEN",
        "sentence_a": "The solid-state drive stores files persistently.",
        "sentence_b": "An SSD stores files persistently.",
        "label": 1,
    },
    {
        "id": "ssd_both_unseen_01",
        "category": "SSD/Storage",
        "factor": "BOTH_UNSEEN",
        "sentence_a": "The solid-state drive preserves information without power.",
        "sentence_b": "An SSD keeps stored data available after shutdown.",
        "label": 1,
    },
    {
        "id": "ssd_reversed_01",
        "category": "SSD/Storage",
        "factor": "REVERSED",
        "sentence_a": "Solid-state storage keeps files after shutdown.",
        "sentence_b": "An SSD stores files persistently.",
        "label": 1,
    },

    # ========================================================
    # OS / SYSTEM SOFTWARE
    # ========================================================

    {
        "id": "os_known_01",
        "category": "OS/System Software",
        "factor": "KNOWN",
        "sentence_a": "The operating system manages hardware resources.",
        "sentence_b": "System software controls computer resources.",
        "label": 1,
    },
    {
        "id": "os_entity_01",
        "category": "OS/System Software",
        "factor": "ENTITY",
        "sentence_a": "The operating system manages resources.",
        "sentence_b": "System software manages resources.",
        "label": 1,
    },
    {
        "id": "os_relation_01",
        "category": "OS/System Software",
        "factor": "RELATION",
        "sentence_a": "The operating system manages hardware.",
        "sentence_b": "The operating system controls hardware.",
        "label": 1,
    },
    {
        "id": "os_seen_entity_unseen_relation_01",
        "category": "OS/System Software",
        "factor": "ENTITY_SEEN_RELATION_UNSEEN",
        "sentence_a": "The operating system manages hardware.",
        "sentence_b": "System software coordinates hardware resources.",
        "label": 1,
    },
    {
        "id": "os_unseen_entity_seen_relation_01",
        "category": "OS/System Software",
        "factor": "ENTITY_UNSEEN_RELATION_SEEN",
        "sentence_a": "The platform software manages hardware.",
        "sentence_b": "The operating system manages hardware.",
        "label": 1,
    },
    {
        "id": "os_both_unseen_01",
        "category": "OS/System Software",
        "factor": "BOTH_UNSEEN",
        "sentence_a": "The operating system coordinates hardware components.",
        "sentence_b": "System software controls the computer's hardware.",
        "label": 1,
    },
    {
        "id": "os_reversed_01",
        "category": "OS/System Software",
        "factor": "REVERSED",
        "sentence_a": "System software controls computer resources.",
        "sentence_b": "The operating system manages hardware resources.",
        "label": 1,
    },

    # ========================================================
    # DIFFERENT CONTROLS
    # ========================================================

    {
        "id": "different_01",
        "category": "Control",
        "factor": "DIFFERENT",
        "sentence_a": "The CPU performs calculations.",
        "sentence_b": "The keyboard accepts user input.",
        "label": 0,
    },
    {
        "id": "different_02",
        "category": "Control",
        "factor": "DIFFERENT",
        "sentence_a": "The monitor displays visual information.",
        "sentence_b": "An SSD stores files persistently.",
        "label": 0,
    },
    {
        "id": "different_03",
        "category": "Control",
        "factor": "DIFFERENT",
        "sentence_a": "RAM stores temporary data.",
        "sentence_b": "The operating system manages hardware.",
        "label": 0,
    },
    {
        "id": "different_04",
        "category": "Control",
        "factor": "DIFFERENT",
        "sentence_a": "The keyboard receives user input.",
        "sentence_b": "The display presents images.",
        "label": 0,
    },
    {
        "id": "different_05",
        "category": "Control",
        "factor": "DIFFERENT",
        "sentence_a": "An SSD keeps files after shutdown.",
        "sentence_b": "The CPU executes instructions.",
        "label": 0,
    },
    {
        "id": "different_06",
        "category": "Control",
        "factor": "DIFFERENT",
        "sentence_a": "System software controls hardware.",
        "sentence_b": "RAM stores temporary information.",
        "label": 0,
    },
]


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():
    tokenizer = SemanticPairTokenizerV7.build_from_vocabulary_file(
        VOCABULARY_FILE
    )

    vocab_size = len(tokenizer.token_to_id)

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

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


# ============================================================
# PREDICTION
# ============================================================

def predict_pair(tokenizer, model, sentence_a, sentence_b):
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

        probability = torch.sigmoid(logits).item()

    predicted_label = 1 if probability >= 0.5 else 0

    return predicted_label, probability


# ============================================================
# FORMAT HELPERS
# ============================================================

def label_name(label):
    return "SAME" if label == 1 else "DIFFERENT"


def factor_display_name(factor):
    names = {
        "KNOWN": "Known baseline",
        "ENTITY": "Unseen entity",
        "RELATION": "Unseen relation",
        "ENTITY_SEEN_RELATION_UNSEEN":
            "Seen entity + unseen relation",
        "ENTITY_UNSEEN_RELATION_SEEN":
            "Unseen entity + seen relation",
        "BOTH_UNSEEN":
            "Both unseen",
        "REVERSED":
            "Reversed order",
        "DIFFERENT": "Different meaning control",
    }

    return names.get(factor, factor)


# ============================================================
# MAIN BENCHMARK
# ============================================================

def main():

    print("=" * 72)
    print("CONTROLLED FACTOR ISOLATION BENCHMARK - V7.2")
    print("=" * 72)

    print()
    print("Mode                : Evaluation Only")
    print(f"Model               : {MODEL_FILE.name}")
    print(f"Vocabulary          : {VOCABULARY_FILE.name}")
    print(f"Device              : {DEVICE}")
    print(f"Benchmark pairs     : {len(BENCHMARK)}")
    print("Training            : NO")
    print("Checkpoint modified : NO")
    print("Protected benchmark : UNCHANGED")
    print()

    tokenizer, model = load_model()

    print(f"Vocabulary size     : {len(tokenizer.token_to_id)}")
    print(
        f"Model parameters    : "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    print()
    print("=" * 72)
    print("INDIVIDUAL RESULTS")
    print("=" * 72)

    results = []

    for index, item in enumerate(BENCHMARK, start=1):

        predicted, probability = predict_pair(
            tokenizer,
            model,
            item["sentence_a"],
            item["sentence_b"],
        )

        correct = predicted == item["label"]

        result = {
            **item,
            "predicted": predicted,
            "probability": probability,
            "correct": correct,
        }

        results.append(result)

        status = "PASS" if correct else "FAIL"

        print()
        print(
            f"[{index:02d}] "
            f"{item['category']} | "
            f"{factor_display_name(item['factor'])}"
        )

        print(f"A: {item['sentence_a']}")
        print(f"B: {item['sentence_b']}")

        print(
            f"Expected : {label_name(item['label'])}"
        )

        print(
            f"Predicted: {label_name(predicted)} "
            f"| P(SAME)={probability:.4f}"
        )

        print(f"Result   : {status}")


    # ========================================================
    # OVERALL
    # ========================================================

    total = len(results)
    correct_total = sum(r["correct"] for r in results)

    overall_accuracy = (
        correct_total / total * 100
        if total
        else 0.0
    )

    print()
    print("=" * 72)
    print("OVERALL RESULT")
    print("=" * 72)

    print(f"Total    : {total}")
    print(f"Correct  : {correct_total}")
    print(f"Incorrect: {total - correct_total}")
    print(f"Accuracy : {overall_accuracy:.2f}%")


    # ========================================================
    # FACTOR ANALYSIS
    # ========================================================

    print()
    print("=" * 72)
    print("FACTOR ANALYSIS")
    print("=" * 72)

    factors = []

    for result in results:
        factor = result["factor"]

        if factor not in factors:
            factors.append(factor)

    for factor in factors:

        subset = [
            r for r in results
            if r["factor"] == factor
        ]

        factor_total = len(subset)
        factor_correct = sum(
            r["correct"]
            for r in subset
        )

        accuracy = (
            factor_correct / factor_total * 100
            if factor_total
            else 0.0
        )

        print(
            f"{factor_display_name(factor):35s} "
            f"{factor_correct:2d}/{factor_total:2d} "
            f"= {accuracy:6.2f}%"
        )


    # ========================================================
    # SAME / DIFFERENT ANALYSIS
    # ========================================================

    print()
    print("=" * 72)
    print("LABEL ANALYSIS")
    print("=" * 72)

    for label in [1, 0]:

        subset = [
            r for r in results
            if r["label"] == label
        ]

        label_total = len(subset)
        label_correct = sum(
            r["correct"]
            for r in subset
        )

        accuracy = (
            label_correct / label_total * 100
            if label_total
            else 0.0
        )

        print(
            f"{label_name(label):10s}: "
            f"{label_correct}/{label_total} "
            f"= {accuracy:.2f}%"
        )


    # ========================================================
    # CATEGORY ANALYSIS
    # ========================================================

    print()
    print("=" * 72)
    print("CATEGORY ANALYSIS")
    print("=" * 72)

    categories = []

    for result in results:
        category = result["category"]

        if category not in categories:
            categories.append(category)

    for category in categories:

        subset = [
            r for r in results
            if r["category"] == category
        ]

        category_total = len(subset)
        category_correct = sum(
            r["correct"]
            for r in subset
        )

        accuracy = (
            category_correct / category_total * 100
            if category_total
            else 0.0
        )

        print(
            f"{category:25s} "
            f"{category_correct:2d}/{category_total:2d} "
            f"= {accuracy:6.2f}%"
        )


    # ========================================================
    # FAILURES
    # ========================================================

    failures = [
        r for r in results
        if not r["correct"]
    ]

    print()
    print("=" * 72)
    print("FAILURE SUMMARY")
    print("=" * 72)

    if not failures:
        print("No failures.")

    else:

        for result in failures:

            print()
            print(
                f"{result['id']} | "
                f"{result['category']} | "
                f"{factor_display_name(result['factor'])}"
            )

            print(
                f"Expected={label_name(result['label'])} "
                f"Predicted={label_name(result['predicted'])} "
                f"P(SAME)={result['probability']:.4f}"
            )

            print(f"A: {result['sentence_a']}")
            print(f"B: {result['sentence_b']}")


    # ========================================================
    # DIAGNOSTIC INTERPRETATION
    # ========================================================

    print()
    print("=" * 72)
    print("DIAGNOSTIC INTERPRETATION")
    print("=" * 72)

    factor_accuracy = {}

    for factor in factors:

        subset = [
            r for r in results
            if r["factor"] == factor
        ]

        if subset:
            factor_accuracy[factor] = (
                sum(r["correct"] for r in subset)
                / len(subset)
                * 100
            )

    print()

    print(
        "This benchmark isolates entity and relation "
        "generalization without performing training."
    )

    print(
        "Use the factor-level results to determine whether "
        "V7.2's weakness is primarily entity substitution, "
        "relation substitution, compositional combination, "
        "or pair-order sensitivity."
    )

    print()

    if "ENTITY" in factor_accuracy:
        print(
            f"Unseen Entity accuracy     : "
            f"{factor_accuracy['ENTITY']:.2f}%"
        )

    if "RELATION" in factor_accuracy:
        print(
            f"Unseen Relation accuracy   : "
            f"{factor_accuracy['RELATION']:.2f}%"
        )

    if "BOTH_UNSEEN" in factor_accuracy:
        print(
            f"Both Unseen accuracy       : "
            f"{factor_accuracy['BOTH_UNSEEN']:.2f}%"
        )

    if "REVERSED" in factor_accuracy:
        print(
            f"Reversed accuracy          : "
            f"{factor_accuracy['REVERSED']:.2f}%"
        )

    print()
    print(
        "No model checkpoint or protected evaluation dataset "
        "was modified."
    )

    print("=" * 72)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()