"""
Semantic Robustness Benchmark - V7.4

Evaluation-only benchmark.

IMPORTANT:
    - Uses the protected semantic_robustness_v7.jsonl dataset.
    - Does NOT modify the protected dataset.
    - Does NOT train the model.
    - Does NOT modify the V7.4 checkpoint.
    - Uses the same tokenizer construction as V7.4 training.

Purpose:
    Compare V7.4 against the protected 40-pair benchmark.
"""

import sys
import json
from pathlib import Path

import torch


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORTS
# ============================================================

from ai_core.semantic_pair_transformer_v7 import (
    SemanticPairTransformerV7
)

from learning.dataset.semantic_pair_tokenizer_v7 import (
    SemanticPairTokenizerV7
)


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

MAX_SEQUENCE_LENGTH = 256

MODEL_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_4.pt"
)

BASE_VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_vocabulary_rebuilt.json"
)

PROTECTED_DATASET_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)


# ============================================================
# JSONL LOADING
# ============================================================

def load_jsonl(file_path):

    records = []

    with open(
        file_path,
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

            try:
                record = json.loads(line)

            except json.JSONDecodeError as error:

                raise ValueError(
                    f"Invalid JSON at line "
                    f"{line_number}: {error}"
                )

            records.append(record)

    return records


# ============================================================
# RECORD NORMALIZATION
# ============================================================

def normalize_record(record):

    sentence_a = record.get(
        "sentence_a",
        record.get("text_a"),
    )

    sentence_b = record.get(
        "sentence_b",
        record.get("text_b"),
    )

    label = record["label"]

    if sentence_a is None:

        raise ValueError(
            f"Missing sentence_a/text_a: "
            f"{record}"
        )

    if sentence_b is None:

        raise ValueError(
            f"Missing sentence_b/text_b: "
            f"{record}"
        )

    if isinstance(label, str):

        normalized_label = (
            label.strip().upper()
        )

        if normalized_label == "SAME":

            label = 1

        elif normalized_label == "DIFFERENT":

            label = 0

        else:

            raise ValueError(
                f"Unknown label: {label}"
            )

    else:

        label = int(label)

        if label not in (0, 1):

            raise ValueError(
                f"Invalid label: {label}"
            )

    return {
        "id": record.get(
            "id",
            "unknown",
        ),
        "category": record.get(
            "category",
            "Unknown",
        ),
        "sentence_a": sentence_a,
        "sentence_b": sentence_b,
        "label": label,
    }


# ============================================================
# TOKENIZER + MODEL
# ============================================================

def load_model():

    # --------------------------------------------------------
    # IMPORTANT
    #
    # V7.4 training uses the original base vocabulary file
    # and SemanticPairTokenizerV7.build_from_vocabulary_file().
    #
    # The V7.4 saved vocabulary wrapper is not passed back into
    # the tokenizer because its format differs from the tokenizer
    # builder's expected "vocabulary" structure.
    # --------------------------------------------------------

    tokenizer = (
        SemanticPairTokenizerV7
        .build_from_vocabulary_file(
            BASE_VOCABULARY_FILE
        )
    )

    vocab_size = len(
        tokenizer.token_to_id
    )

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

    # V7.4 trainer saves raw state_dict.
    #
    # This also supports metadata-wrapped checkpoints
    # for robustness.

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        state_dict = (
            checkpoint["model_state_dict"]
        )

    else:

        state_dict = checkpoint

    model.load_state_dict(
        state_dict
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


# ============================================================
# PREDICTION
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

        probability = (
            torch.sigmoid(logits)
            .item()
        )

    predicted_label = (
        1
        if probability >= 0.5
        else 0
    )

    return predicted_label, probability


# ============================================================
# LABEL
# ============================================================

def label_name(label):

    if label == 1:

        return "SAME"

    return "DIFFERENT"


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 72)
    print("SEMANTIC ROBUSTNESS BENCHMARK - V7.4")
    print("=" * 72)

    print()

    print(
        "Mode                : Evaluation Only"
    )

    print(
        "Model               :",
        MODEL_FILE.name,
    )

    print(
        "Protected dataset   :",
        PROTECTED_DATASET_FILE.name,
    )

    print(
        "Base vocabulary     :",
        BASE_VOCABULARY_FILE.name,
    )

    print(
        "Device              :",
        DEVICE,
    )

    print(
        "Training            : NO"
    )

    print(
        "Checkpoint modified : NO"
    )

    print(
        "Protected benchmark : READ ONLY"
    )

    print()

    # ========================================================
    # LOAD MODEL
    # ========================================================

    tokenizer, model = load_model()

    # ========================================================
    # LOAD PROTECTED DATASET
    # ========================================================

    records = load_jsonl(
        PROTECTED_DATASET_FILE
    )

    records = [
        normalize_record(record)
        for record in records
    ]

    print(
        "Vocabulary size     :",
        len(tokenizer.token_to_id),
    )

    print(
        "Model parameters    :",
        f"{sum(p.numel() for p in model.parameters()):,}",
    )

    print(
        "Benchmark pairs     :",
        len(records),
    )

    # ========================================================
    # EVALUATION
    # ========================================================

    results = []

    print()
    print("=" * 72)
    print("INDIVIDUAL RESULTS")
    print("=" * 72)

    for index, record in enumerate(
        records,
        start=1,
    ):

        predicted, probability = (
            predict_pair(
                tokenizer,
                model,
                record["sentence_a"],
                record["sentence_b"],
            )
        )

        correct = (
            predicted
            == record["label"]
        )

        result = {
            **record,
            "predicted": predicted,
            "probability": probability,
            "correct": correct,
        }

        results.append(result)

        status = (
            "PASS"
            if correct
            else "FAIL"
        )

        print()

        print(
            f"[{index:02d}] "
            f"{record['category']}"
        )

        print(
            f"A: {record['sentence_a']}"
        )

        print(
            f"B: {record['sentence_b']}"
        )

        print(
            f"Expected : "
            f"{label_name(record['label'])}"
        )

        print(
            f"Predicted: "
            f"{label_name(predicted)} "
            f"| P(SAME)={probability:.4f}"
        )

        print(
            f"Result   : {status}"
        )

    # ========================================================
    # OVERALL
    # ========================================================

    total = len(results)

    correct = sum(
        result["correct"]
        for result in results
    )

    incorrect = (
        total - correct
    )

    overall_accuracy = (
        correct / total * 100
        if total
        else 0.0
    )

    # ========================================================
    # SAME
    # ========================================================

    same_results = [
        result
        for result in results
        if result["label"] == 1
    ]

    same_correct = sum(
        result["correct"]
        for result in same_results
    )

    same_accuracy = (
        same_correct
        / len(same_results)
        * 100
        if same_results
        else 0.0
    )

    # ========================================================
    # DIFFERENT
    # ========================================================

    different_results = [
        result
        for result in results
        if result["label"] == 0
    ]

    different_correct = sum(
        result["correct"]
        for result in different_results
    )

    different_accuracy = (
        different_correct
        / len(different_results)
        * 100
        if different_results
        else 0.0
    )

    # ========================================================
    # OVERALL RESULT
    # ========================================================

    print()
    print("=" * 72)
    print("OVERALL RESULT")
    print("=" * 72)

    print(
        f"Total    : {total}"
    )

    print(
        f"Correct  : {correct}"
    )

    print(
        f"Incorrect: {incorrect}"
    )

    print(
        f"Accuracy : {overall_accuracy:.2f}%"
    )

    print()

    print(
        f"SAME      : "
        f"{same_correct}/"
        f"{len(same_results)} "
        f"= {same_accuracy:.2f}%"
    )

    print(
        f"DIFFERENT : "
        f"{different_correct}/"
        f"{len(different_results)} "
        f"= {different_accuracy:.2f}%"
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

            categories.append(
                category
            )

    for category in categories:

        category_results = [
            result
            for result in results
            if result["category"]
            == category
        ]

        category_correct = sum(
            result["correct"]
            for result in category_results
        )

        category_total = len(
            category_results
        )

        category_accuracy = (
            category_correct
            / category_total
            * 100
            if category_total
            else 0.0
        )

        print(
            f"{category:25s} "
            f"{category_correct:2d}/"
            f"{category_total:2d} "
            f"= {category_accuracy:6.2f}%"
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

    if not failures:

        print(
            "No failures."
        )

    else:

        for result in failures:

            print()

            print(
                f"{result['id']} | "
                f"{result['category']}"
            )

            print(
                f"Expected="
                f"{label_name(result['label'])} "
                f"Predicted="
                f"{label_name(result['predicted'])} "
                f"P(SAME)="
                f"{result['probability']:.4f}"
            )

            print(
                f"A: {result['sentence_a']}"
            )

            print(
                f"B: {result['sentence_b']}"
            )

    # ========================================================
    # V7.4 COMPARISON
    # ========================================================

    print()
    print("=" * 72)
    print("V7.4 VS V7.2")
    print("=" * 72)

    print()

    print(
        "V7.2 baseline"
    )

    print(
        "Overall   : 72.50%"
    )

    print(
        "SAME      : 54.17%"
    )

    print(
        "DIFFERENT : 100.00%"
    )

    print()

    print(
        "V7.4 result"
    )

    print(
        f"Overall   : "
        f"{overall_accuracy:.2f}%"
    )

    print(
        f"SAME      : "
        f"{same_accuracy:.2f}%"
    )

    print(
        f"DIFFERENT : "
        f"{different_accuracy:.2f}%"
    )

    print()

    overall_delta = (
        overall_accuracy
        - 72.50
    )

    same_delta = (
        same_accuracy
        - 54.17
    )

    different_delta = (
        different_accuracy
        - 100.00
    )

    print(
        f"Overall delta   : "
        f"{overall_delta:+.2f}%"
    )

    print(
        f"SAME delta      : "
        f"{same_delta:+.2f}%"
    )

    print(
        f"DIFFERENT delta : "
        f"{different_delta:+.2f}%"
    )

    print()
    print(
        "Acceptance requires evaluating "
        "generalization, not training accuracy alone."
    )

    print(
        "Protected benchmark remains unchanged."
    )

    print("=" * 72)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()