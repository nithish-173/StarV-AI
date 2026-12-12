import sys
from pathlib import Path

# ============================================================
# Project Root / Import Path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Imports
# ============================================================

import json
import re
import torch

from ai_core.semantic_pair_transformer_v7 import (
    SemanticPairTransformerV7,
)

from learning.dataset.semantic_pair_tokenizer_v7 import (
    SemanticPairTokenizerV7,
)


# ============================================================
# Paths
# ============================================================

BASE_VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_vocabulary_rebuilt.json"
)

V7_2_MODEL_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_2.pt"
)

BENCHMARK_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)


# ============================================================
# Configuration
# ============================================================

MAX_SEQUENCE_LENGTH = 256

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
DROPOUT = 0.1

DEVICE = torch.device("cpu")


# ============================================================
# Category Detection
# ============================================================

CATEGORY_KEYWORDS = {
    "CPU/Processor": [
        "cpu",
        "processor",
        "instruction",
        "instructions",
        "calculation",
        "calculations",
        "computation",
        "computations",
        "operation",
        "operations",
        "task",
        "tasks",
    ],

    "Display/Monitor": [
        "monitor",
        "display",
        "screen",
        "image",
        "images",
        "visual",
        "output",
        "information",
        "graphical",
        "graphics",
    ],

    "RAM/Memory": [
        "ram",
        "memory",
        "temporary",
        "working",
        "storage",
        "data",
        "programs",
        "applications",
        "active",
    ],

    "Keyboard/Input": [
        "keyboard",
        "input",
        "text",
        "enter",
        "information",
        "device",
        "type",
        "users",
        "user",
    ],

    "SSD/Storage": [
        "ssd",
        "solid-state",
        "storage",
        "persistent",
        "permanent",
        "files",
        "data",
        "shutdown",
        "stored",
    ],

    "OS/System Software": [
        "os",
        "operating",
        "system",
        "software",
        "hardware",
        "resources",
        "control",
        "manages",
        "manages",
        "coordinates",
    ],
}


# ============================================================
# Load Benchmark
# ============================================================

def load_benchmark(path):

    records = []

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            record = json.loads(line)

            if (
                "text_a" in record
                and "text_b" in record
            ):

                text_a = record["text_a"]
                text_b = record["text_b"]

            elif (
                "sentence_a" in record
                and "sentence_b" in record
            ):

                text_a = record["sentence_a"]
                text_b = record["sentence_b"]

            else:

                raise ValueError(
                    f"Missing pair fields at line "
                    f"{line_number}"
                )

            raw_label = record["label"]

            if isinstance(raw_label, str):

                label_name = (
                    raw_label.strip().upper()
                )

                if label_name == "SAME":
                    label = 1

                elif label_name == "DIFFERENT":
                    label = 0

                else:

                    raise ValueError(
                        f"Unknown label at line "
                        f"{line_number}"
                    )

            else:

                label = int(raw_label)

            records.append(
                {
                    "id": record.get(
                        "id",
                        f"pair_{len(records) + 1:02d}",
                    ),
                    "text_a": str(text_a),
                    "text_b": str(text_b),
                    "label": label,
                }
            )

    return records


# ============================================================
# Tokenization for Analysis
# ============================================================

def simple_tokens(text):

    return re.findall(
        r"[a-z0-9]+(?:-[a-z0-9]+)*",
        text.lower(),
    )


# ============================================================
# Lexical Analysis
# ============================================================

def lexical_analysis(text_a, text_b):

    tokens_a = simple_tokens(text_a)
    tokens_b = simple_tokens(text_b)

    set_a = set(tokens_a)
    set_b = set(tokens_b)

    shared = sorted(
        set_a.intersection(set_b)
    )

    unique_a = sorted(
        set_a - set_b
    )

    unique_b = sorted(
        set_b - set_a
    )

    union = set_a.union(set_b)

    if union:

        jaccard = (
            len(set_a.intersection(set_b))
            / len(union)
        )

    else:

        jaccard = 0.0

    total_tokens = (
        len(tokens_a)
        + len(tokens_b)
    )

    shared_token_ratio = (
        2 * len(shared)
        / total_tokens
        if total_tokens
        else 0.0
    )

    return {
        "tokens_a": tokens_a,
        "tokens_b": tokens_b,
        "shared": shared,
        "unique_a": unique_a,
        "unique_b": unique_b,
        "shared_count": len(shared),
        "unique_a_count": len(unique_a),
        "unique_b_count": len(unique_b),
        "jaccard": jaccard,
        "shared_ratio": shared_token_ratio,
    }


# ============================================================
# Category Detection
# ============================================================

def detect_category(text_a, text_b):

    combined = (
        f"{text_a} {text_b}"
    ).lower()

    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():

        score = 0

        for keyword in keywords:

            if keyword.lower() in combined:
                score += 1

        if score > 0:
            scores[category] = score

    if not scores:
        return "Unknown"

    return max(
        scores,
        key=scores.get,
    )


# ============================================================
# Load V7.2 Model
# ============================================================

def load_model():

    tokenizer = (
        SemanticPairTokenizerV7
        .build_from_vocabulary_file(
            BASE_VOCABULARY_FILE
        )
    )

    model = SemanticPairTransformerV7(
        vocab_size=len(
            tokenizer.token_to_id
        ),
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
        num_segments=2,
    )

    checkpoint = torch.load(
        V7_2_MODEL_FILE,
        map_location=DEVICE,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        state_dict = checkpoint[
            "model_state_dict"
        ]

    else:

        state_dict = checkpoint

    model.load_state_dict(
        state_dict
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


# ============================================================
# Evaluate Pair
# ============================================================

def evaluate_pair(
    tokenizer,
    model,
    text_a,
    text_b,
):

    encoded = tokenizer.encode_pair(
        text_a,
        text_b,
        max_length=MAX_SEQUENCE_LENGTH,
    )

    token_ids = torch.tensor(
        [
            encoded["token_ids"][
                :MAX_SEQUENCE_LENGTH
            ]
        ],
        dtype=torch.long,
        device=DEVICE,
    )

    segment_ids = torch.tensor(
        [
            encoded["segment_ids"][
                :MAX_SEQUENCE_LENGTH
            ]
        ],
        dtype=torch.long,
        device=DEVICE,
    )

    attention_mask = torch.tensor(
        [
            encoded["attention_mask"][
                :MAX_SEQUENCE_LENGTH
            ]
        ],
        dtype=torch.long,
        device=DEVICE,
    )

    with torch.no_grad():

        logits = model(
            token_ids,
            segment_ids,
            attention_mask,
        )

        probability_same = torch.sigmoid(
            logits
        ).item()

    predicted = (
        1
        if probability_same >= 0.5
        else 0
    )

    return predicted, probability_same


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("V7.2 LEXICAL OVERLAP ANALYSIS")
    print("=" * 70)

    print()
    print("Purpose:")
    print(
        "Determine whether V7.2 depends heavily "
        "on surface-level word overlap."
    )

    print()
    print("Evaluation only.")
    print("No training.")
    print("Protected benchmark remains read-only.")

    # ========================================================
    # Load
    # ========================================================

    records = load_benchmark(
        BENCHMARK_FILE
    )

    tokenizer, model = load_model()

    print()
    print(
        f"Benchmark pairs : {len(records)}"
    )

    print(
        f"Vocabulary      : "
        f"{len(tokenizer.token_to_id)}"
    )

    # ========================================================
    # Analyze SAME pairs
    # ========================================================

    same_results = []

    for record in records:

        if record["label"] != 1:
            continue

        lexical = lexical_analysis(
            record["text_a"],
            record["text_b"],
        )

        predicted, probability = evaluate_pair(
            tokenizer,
            model,
            record["text_a"],
            record["text_b"],
        )

        same_results.append(
            {
                "id": record["id"],
                "category": detect_category(
                    record["text_a"],
                    record["text_b"],
                ),
                "text_a": record["text_a"],
                "text_b": record["text_b"],
                "probability": probability,
                "correct": predicted == 1,
                **lexical,
            }
        )

    # ========================================================
    # Detailed SAME Pair Table
    # ========================================================

    print()
    print("=" * 70)
    print("SAME-PAIR LEXICAL DETAILS")
    print("=" * 70)

    for result in same_results:

        status = (
            "PASS"
            if result["correct"]
            else "FAIL"
        )

        print()
        print(
            f"[{result['id']}] "
            f"{status} | "
            f"{result['category']}"
        )

        print(
            f"  P(SAME)       : "
            f"{result['probability']:.4f}"
        )

        print(
            f"  Jaccard       : "
            f"{result['jaccard']:.4f}"
        )

        print(
            f"  Shared ratio  : "
            f"{result['shared_ratio']:.4f}"
        )

        print(
            f"  Shared tokens : "
            f"{result['shared']}"
        )

        print(
            f"  Unique A      : "
            f"{result['unique_a']}"
        )

        print(
            f"  Unique B      : "
            f"{result['unique_b']}"
        )

        print(
            f"  A             : "
            f"{result['text_a']}"
        )

        print(
            f"  B             : "
            f"{result['text_b']}"
        )

    # ========================================================
    # PASS vs FAIL Statistics
    # ========================================================

    passed = [
        result
        for result in same_results
        if result["correct"]
    ]

    failed = [
        result
        for result in same_results
        if not result["correct"]
    ]

    print()
    print("=" * 70)
    print("PASS vs FAIL LEXICAL STATISTICS")
    print("=" * 70)

    def average(items, key):

        if not items:
            return 0.0

        return (
            sum(
                item[key]
                for item in items
            )
            / len(items)
        )

    print()

    print(
        f"{'Metric':<25}"
        f"{'PASS':>15}"
        f"{'FAIL':>15}"
    )

    print("-" * 55)

    metrics = [
        (
            "Jaccard overlap",
            "jaccard",
        ),
        (
            "Shared token ratio",
            "shared_ratio",
        ),
        (
            "Shared token count",
            "shared_count",
        ),
        (
            "Unique A token count",
            "unique_a_count",
        ),
        (
            "Unique B token count",
            "unique_b_count",
        ),
        (
            "P(SAME)",
            "probability",
        ),
    ]

    for name, key in metrics:

        print(
            f"{name:<25}"
            f"{average(passed, key):>15.4f}"
            f"{average(failed, key):>15.4f}"
        )

    # ========================================================
    # Category Statistics
    # ========================================================

    categories = {}

    for result in same_results:

        category = result["category"]

        categories.setdefault(
            category,
            {
                "pass": [],
                "fail": [],
            },
        )

        if result["correct"]:
            categories[category]["pass"].append(
                result
            )
        else:
            categories[category]["fail"].append(
                result
            )

    print()
    print("=" * 70)
    print("CATEGORY LEXICAL COMPARISON")
    print("=" * 70)

    print()
    print(
        f"{'Category':<22}"
        f"{'PASS Jaccard':>15}"
        f"{'FAIL Jaccard':>15}"
        f"{'PASS Shared':>15}"
        f"{'FAIL Shared':>15}"
    )

    print("-" * 85)

    for category, data in sorted(
        categories.items()
    ):

        print(
            f"{category:<22}"
            f"{average(data['pass'], 'jaccard'):>15.4f}"
            f"{average(data['fail'], 'jaccard'):>15.4f}"
            f"{average(data['pass'], 'shared_count'):>15.2f}"
            f"{average(data['fail'], 'shared_count'):>15.2f}"
        )

    # ========================================================
    # Most Lexically Similar Failures
    # ========================================================

    failed_by_overlap = sorted(
        failed,
        key=lambda item: item["jaccard"],
        reverse=True,
    )

    print()
    print("=" * 70)
    print("FAILED SAME PAIRS WITH HIGH LEXICAL OVERLAP")
    print("=" * 70)

    for result in failed_by_overlap:

        print()
        print(
            f"[{result['id']}] "
            f"Jaccard={result['jaccard']:.4f} "
            f"Shared={result['shared']}"
        )

        print(
            f"  A: {result['text_a']}"
        )

        print(
            f"  B: {result['text_b']}"
        )

    # ========================================================
    # Most Lexically Different Failures
    # ========================================================

    failed_by_difference = sorted(
        failed,
        key=lambda item: item["jaccard"],
    )

    print()
    print("=" * 70)
    print("FAILED SAME PAIRS WITH LOW LEXICAL OVERLAP")
    print("=" * 70)

    for result in failed_by_difference:

        print()
        print(
            f"[{result['id']}] "
            f"Jaccard={result['jaccard']:.4f} "
            f"Shared={result['shared']}"
        )

        print(
            f"  A: {result['text_a']}"
        )

        print(
            f"  B: {result['text_b']}"
        )

    # ========================================================
    # Final
    # ========================================================

    print()
    print("=" * 70)
    print("V7.2 LEXICAL ANALYSIS COMPLETE")
    print("=" * 70)

    print()
    print("No training was performed.")
    print("No benchmark data was modified.")
    print("V7.2 checkpoint remains untouched.")

    print("=" * 70)


if __name__ == "__main__":
    main()