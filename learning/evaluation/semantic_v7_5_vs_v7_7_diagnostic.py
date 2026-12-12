import json
import sys
from pathlib import Path

import torch


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7
from learning.dataset.semantic_pair_tokenizer_v7 import SemanticPairTokenizerV7


# ============================================================
# PATHS
# ============================================================

AI_CORE_DIR = PROJECT_ROOT / "ai_core"

V7_5_CHECKPOINT = AI_CORE_DIR / "semantic_pair_transformer_v7_5.pt"
V7_5_VOCABULARY = AI_CORE_DIR / "semantic_pair_transformer_v7_5_vocabulary.json"

V7_7_CHECKPOINT = AI_CORE_DIR / "semantic_pair_transformer_v7_7.pt"
V7_7_VOCABULARY = AI_CORE_DIR / "semantic_pair_transformer_v7_7_vocabulary.json"


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 256
DROPOUT = 0.1


# ============================================================
# CONTROLLED-FACTOR BENCHMARK
# Preserve these examples unchanged.
# ============================================================

BENCHMARK = [
    # Known baseline
    {"id": "known_001", "category": "CPU", "factor": "KNOWN_BASELINE", "sentence_a": "The CPU executes instructions.", "sentence_b": "The processor carries out instructions.", "label": 1},
    {"id": "known_002", "category": "DISPLAY", "factor": "KNOWN_BASELINE", "sentence_a": "The display shows visual information.", "sentence_b": "The monitor presents visual information.", "label": 1},
    {"id": "known_003", "category": "RAM", "factor": "KNOWN_BASELINE", "sentence_a": "RAM temporarily stores data.", "sentence_b": "Memory temporarily holds data.", "label": 1},
    {"id": "known_004", "category": "KEYBOARD", "factor": "KNOWN_BASELINE", "sentence_a": "The keyboard accepts user input.", "sentence_b": "The keyboard receives input from the user.", "label": 1},
    {"id": "known_005", "category": "SSD", "factor": "KNOWN_BASELINE", "sentence_a": "The SSD stores files.", "sentence_b": "The storage drive keeps files.", "label": 1},
    {"id": "known_006", "category": "OS", "factor": "KNOWN_BASELINE", "sentence_a": "The operating system manages hardware.", "sentence_b": "System software controls hardware resources.", "label": 1},

    # Unseen entity
    {"id": "entity_001", "category": "CPU", "factor": "UNSEEN_ENTITY", "sentence_a": "The processor executes instructions.", "sentence_b": "The CPU carries out instructions.", "label": 1},
    {"id": "entity_002", "category": "DISPLAY", "factor": "UNSEEN_ENTITY", "sentence_a": "The screen presents visual information.", "sentence_b": "The monitor displays visual information.", "label": 1},
    {"id": "entity_003", "category": "RAM", "factor": "UNSEEN_ENTITY", "sentence_a": "Main memory temporarily holds data.", "sentence_b": "RAM temporarily keeps data.", "label": 1},
    {"id": "entity_004", "category": "KEYBOARD", "factor": "UNSEEN_ENTITY", "sentence_a": "The input device receives user input.", "sentence_b": "The keyboard accepts user input.", "label": 1},
    {"id": "entity_005", "category": "SSD", "factor": "UNSEEN_ENTITY", "sentence_a": "The solid-state drive stores files.", "sentence_b": "The SSD keeps files.", "label": 1},
    {"id": "entity_006", "category": "OS", "factor": "UNSEEN_ENTITY", "sentence_a": "The system software manages hardware.", "sentence_b": "The operating system controls hardware resources.", "label": 1},

    # Unseen relation
    {"id": "relation_001", "category": "CPU", "factor": "UNSEEN_RELATION", "sentence_a": "The CPU is responsible for instruction processing.", "sentence_b": "The processor handles instruction execution.", "label": 1},
    {"id": "relation_002", "category": "DISPLAY", "factor": "UNSEEN_RELATION", "sentence_a": "The display provides a visual output.", "sentence_b": "The monitor gives visual output.", "label": 1},
    {"id": "relation_003", "category": "RAM", "factor": "UNSEEN_RELATION", "sentence_a": "RAM provides temporary working storage.", "sentence_b": "Memory acts as temporary working storage.", "label": 1},
    {"id": "relation_004", "category": "KEYBOARD", "factor": "UNSEEN_RELATION", "sentence_a": "The keyboard is used to enter information.", "sentence_b": "The input device allows information entry.", "label": 1},
    {"id": "relation_005", "category": "SSD", "factor": "UNSEEN_RELATION", "sentence_a": "The SSD provides persistent data storage.", "sentence_b": "The storage drive maintains data permanently.", "label": 1},
    {"id": "relation_006", "category": "OS", "factor": "UNSEEN_RELATION", "sentence_a": "The operating system coordinates hardware resources.", "sentence_b": "System software coordinates hardware components.", "label": 1},

    # Seen entity + unseen relation
    {"id": "entity_seen_relation_unseen_001", "category": "CPU", "factor": "SEEN_ENTITY_UNSEEN_RELATION", "sentence_a": "The CPU is responsible for instruction execution.", "sentence_b": "The processor handles the execution of instructions.", "label": 1},
    {"id": "entity_seen_relation_unseen_002", "category": "DISPLAY", "factor": "SEEN_ENTITY_UNSEEN_RELATION", "sentence_a": "The display provides visual output.", "sentence_b": "The monitor gives visual output.", "label": 1},
    {"id": "entity_seen_relation_unseen_003", "category": "RAM", "factor": "SEEN_ENTITY_UNSEEN_RELATION", "sentence_a": "RAM provides temporary working storage.", "sentence_b": "Memory acts as temporary storage.", "label": 1},
    {"id": "entity_seen_relation_unseen_004", "category": "KEYBOARD", "factor": "SEEN_ENTITY_UNSEEN_RELATION", "sentence_a": "The keyboard allows information entry.", "sentence_b": "The input device is used to enter information.", "label": 1},
    {"id": "entity_seen_relation_unseen_005", "category": "SSD", "factor": "SEEN_ENTITY_UNSEEN_RELATION", "sentence_a": "The SSD maintains persistent storage.", "sentence_b": "The storage drive keeps data permanently.", "label": 1},
    {"id": "entity_seen_relation_unseen_006", "category": "OS", "factor": "SEEN_ENTITY_UNSEEN_RELATION", "sentence_a": "The operating system coordinates hardware resources.", "sentence_b": "System software coordinates hardware components.", "label": 1},

    # Unseen entity + seen relation
    {"id": "entity_unseen_relation_seen_001", "category": "CPU", "factor": "UNSEEN_ENTITY_SEEN_RELATION", "sentence_a": "The processor executes instructions.", "sentence_b": "The CPU executes instructions.", "label": 1},
    {"id": "entity_unseen_relation_seen_002", "category": "DISPLAY", "factor": "UNSEEN_ENTITY_SEEN_RELATION", "sentence_a": "The screen shows visual information.", "sentence_b": "The monitor shows visual information.", "label": 1},
    {"id": "entity_unseen_relation_seen_003", "category": "RAM", "factor": "UNSEEN_ENTITY_SEEN_RELATION", "sentence_a": "Main memory temporarily stores data.", "sentence_b": "RAM temporarily stores data.", "label": 1},
    {"id": "entity_unseen_relation_seen_004", "category": "KEYBOARD", "factor": "UNSEEN_ENTITY_SEEN_RELATION", "sentence_a": "The input device accepts user input.", "sentence_b": "The keyboard accepts user input.", "label": 1},
    {"id": "entity_unseen_relation_seen_005", "category": "SSD", "factor": "UNSEEN_ENTITY_SEEN_RELATION", "sentence_a": "The solid-state drive stores files.", "sentence_b": "The SSD stores files.", "label": 1},
    {"id": "entity_unseen_relation_seen_006", "category": "OS", "factor": "UNSEEN_ENTITY_SEEN_RELATION", "sentence_a": "System software manages hardware.", "sentence_b": "The operating system manages hardware.", "label": 1},

    # Both unseen
    {"id": "both_unseen_001", "category": "CPU", "factor": "BOTH_UNSEEN", "sentence_a": "The processing unit handles program instructions.", "sentence_b": "The processor performs instruction processing.", "label": 1},
    {"id": "both_unseen_002", "category": "DISPLAY", "factor": "BOTH_UNSEEN", "sentence_a": "The visual panel produces image output.", "sentence_b": "The screen provides visual output.", "label": 1},
    {"id": "both_unseen_003", "category": "RAM", "factor": "BOTH_UNSEEN", "sentence_a": "Working memory holds temporary information.", "sentence_b": "Main memory provides temporary data storage.", "label": 1},
    {"id": "both_unseen_004", "category": "KEYBOARD", "factor": "BOTH_UNSEEN", "sentence_a": "The typing device enables information entry.", "sentence_b": "The input device allows text entry.", "label": 1},
    {"id": "both_unseen_005", "category": "SSD", "factor": "BOTH_UNSEEN", "sentence_a": "The solid-state storage preserves files.", "sentence_b": "The storage device retains data persistently.", "label": 1},
    {"id": "both_unseen_006", "category": "OS", "factor": "BOTH_UNSEEN", "sentence_a": "The system layer controls hardware resources.", "sentence_b": "The operating environment coordinates hardware.", "label": 1},

    # Reversed
    {"id": "reversed_001", "category": "CPU", "factor": "REVERSED", "sentence_a": "The processor executes instructions.", "sentence_b": "The CPU executes instructions.", "label": 1},
    {"id": "reversed_002", "category": "DISPLAY", "factor": "REVERSED", "sentence_a": "The monitor displays visual information.", "sentence_b": "The display shows visual information.", "label": 1},
    {"id": "reversed_003", "category": "RAM", "factor": "REVERSED", "sentence_a": "Memory temporarily stores data.", "sentence_b": "RAM temporarily stores data.", "label": 1},
    {"id": "reversed_004", "category": "KEYBOARD", "factor": "REVERSED", "sentence_a": "The keyboard accepts user input.", "sentence_b": "The input device accepts user input.", "label": 1},
    {"id": "reversed_005", "category": "SSD", "factor": "REVERSED", "sentence_a": "The storage drive stores files.", "sentence_b": "The SSD stores files.", "label": 1},
    {"id": "reversed_006", "category": "OS", "factor": "REVERSED", "sentence_a": "System software manages hardware.", "sentence_b": "The operating system manages hardware.", "label": 1},

    # DIFFERENT controls
    {"id": "different_001", "category": "CPU", "factor": "DIFFERENT_CONTROL", "sentence_a": "The CPU executes instructions.", "sentence_b": "RAM temporarily stores data.", "label": 0},
    {"id": "different_002", "category": "DISPLAY", "factor": "DIFFERENT_CONTROL", "sentence_a": "The display presents visual information.", "sentence_b": "The keyboard accepts user input.", "label": 0},
    {"id": "different_003", "category": "RAM", "factor": "DIFFERENT_CONTROL", "sentence_a": "RAM stores temporary data.", "sentence_b": "The SSD stores files permanently.", "label": 0},
    {"id": "different_004", "category": "KEYBOARD", "factor": "DIFFERENT_CONTROL", "sentence_a": "The keyboard receives user input.", "sentence_b": "The display shows visual information.", "label": 0},
    {"id": "different_005", "category": "SSD", "factor": "DIFFERENT_CONTROL", "sentence_a": "The SSD provides persistent storage.", "sentence_b": "The CPU processes instructions.", "label": 0},
    {"id": "different_006", "category": "OS", "factor": "DIFFERENT_CONTROL", "sentence_a": "System software manages hardware.", "sentence_b": "The monitor presents visual information.", "label": 0},
]


# ============================================================
# MODEL LOADING
# ============================================================

def load_vocabulary(path):
    with open(path, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    token_to_id = {
        str(token): int(token_id)
        for token, token_id in vocabulary["token_to_id"].items()
    }

    return token_to_id


def build_tokenizer(token_to_id):
    tokenizer = SemanticPairTokenizerV7()
    tokenizer.token_to_id = token_to_id
    tokenizer.id_to_token = {
        token_id: token
        for token, token_id in token_to_id.items()
    }
    return tokenizer


def load_model(checkpoint_path, vocab_size):
    model = SemanticPairTransformerV7(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
        num_segments=2,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


# ============================================================
# PREDICTION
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
        logits = model(token_ids, segment_ids, attention_mask)
        probability = torch.sigmoid(logits).item()

    predicted = 1 if probability >= 0.5 else 0
    return predicted, probability


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate_model(name, checkpoint_path, vocabulary_path):
    token_to_id = load_vocabulary(vocabulary_path)
    tokenizer = build_tokenizer(token_to_id)
    model = load_model(checkpoint_path, len(token_to_id))

    results = []

    for item in BENCHMARK:
        predicted, probability = predict(
            model,
            tokenizer,
            item["sentence_a"],
            item["sentence_b"],
        )

        results.append({
            **item,
            "predicted": predicted,
            "probability_same": probability,
            "correct": predicted == item["label"],
        })

    return results


# ============================================================
# COMPARISON
# ============================================================

def label_name(label):
    return "SAME" if label == 1 else "DIFFERENT"


def main():
    print("=" * 76)
    print("V7.5 vs V7.7 CONTROLLED-FACTOR DIAGNOSTIC")
    print("=" * 76)
    print("Evaluation only: YES")
    print("Training: NO")
    print("Protected benchmark modified: NO")
    print()

    results_75 = evaluate_model(
        "V7.5",
        V7_5_CHECKPOINT,
        V7_5_VOCABULARY,
    )

    results_77 = evaluate_model(
        "V7.7",
        V7_7_CHECKPOINT,
        V7_7_VOCABULARY,
    )

    total = len(BENCHMARK)
    correct_75 = sum(item["correct"] for item in results_75)
    correct_77 = sum(item["correct"] for item in results_77)

    print("-" * 76)
    print("OVERALL")
    print("-" * 76)
    print(f"V7.5: {correct_75}/{total} = {correct_75 / total * 100:.2f}%")
    print(f"V7.7: {correct_77}/{total} = {correct_77 / total * 100:.2f}%")

    categories = sorted(set(item["category"] for item in BENCHMARK))
    factors = sorted(set(item["factor"] for item in BENCHMARK))

    print()
    print("-" * 76)
    print("FACTOR COMPARISON")
    print("-" * 76)

    for factor in factors:
        indices = [
            i for i, item in enumerate(BENCHMARK)
            if item["factor"] == factor
        ]

        c75 = sum(results_75[i]["correct"] for i in indices)
        c77 = sum(results_77[i]["correct"] for i in indices)
        n = len(indices)

        print(
            f"{factor}: "
            f"V7.5 {c75}/{n} ({c75 / n * 100:.2f}%) | "
            f"V7.7 {c77}/{n} ({c77 / n * 100:.2f}%)"
        )

    print()
    print("-" * 76)
    print("CATEGORY COMPARISON")
    print("-" * 76)

    for category in categories:
        indices = [
            i for i, item in enumerate(BENCHMARK)
            if item["category"] == category
        ]

        c75 = sum(results_75[i]["correct"] for i in indices)
        c77 = sum(results_77[i]["correct"] for i in indices)
        n = len(indices)

        print(
            f"{category}: "
            f"V7.5 {c75}/{n} ({c75 / n * 100:.2f}%) | "
            f"V7.7 {c77}/{n} ({c77 / n * 100:.2f}%)"
        )

    # Pair-level transition analysis
    both_correct = []
    v75_only_correct = []
    v77_only_correct = []
    both_failed = []

    for r75, r77 in zip(results_75, results_77):
        if r75["correct"] and r77["correct"]:
            both_correct.append(r75["id"])
        elif r75["correct"] and not r77["correct"]:
            v75_only_correct.append(r75["id"])
        elif not r75["correct"] and r77["correct"]:
            v77_only_correct.append(r75["id"])
        else:
            both_failed.append(r75["id"])

    print()
    print("-" * 76)
    print("PAIR-LEVEL TRANSITIONS")
    print("-" * 76)
    print(f"Both correct ({len(both_correct)}): {', '.join(both_correct) or 'None'}")
    print(f"V7.5 correct, V7.7 failed ({len(v75_only_correct)}): {', '.join(v75_only_correct) or 'None'}")
    print(f"V7.7 correct, V7.5 failed ({len(v77_only_correct)}): {', '.join(v77_only_correct) or 'None'}")
    print(f"Both failed ({len(both_failed)}): {', '.join(both_failed) or 'None'}")

    print()
    print("-" * 76)
    print("CHANGED PREDICTIONS")
    print("-" * 76)

    changed = [
        (r75, r77)
        for r75, r77 in zip(results_75, results_77)
        if r75["predicted"] != r77["predicted"]
    ]

    if not changed:
        print("No prediction changes.")
    else:
        for r75, r77 in changed:
            print()
            print(f"[{r75['id']}] {r75['factor']} / {r75['category']}")
            print(f"Expected: {label_name(r75['label'])}")
            print(
                f"V7.5: {label_name(r75['predicted'])} "
                f"P(SAME)={r75['probability_same']:.4f} "
                f"({'correct' if r75['correct'] else 'wrong'})"
            )
            print(
                f"V7.7: {label_name(r77['predicted'])} "
                f"P(SAME)={r77['probability_same']:.4f} "
                f"({'correct' if r77['correct'] else 'wrong'})"
            )
            print(f"A: {r75['sentence_a']}")
            print(f"B: {r75['sentence_b']}")

    print()
    print("=" * 76)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 76)
    print("Training performed: NO")
    print("Checkpoints modified: NO")
    print("Benchmark data modified: NO")


if __name__ == "__main__":
    main()