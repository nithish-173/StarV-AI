import json
from pathlib import Path

import torch

from ai_core.semantic_pair_transformer_v7 import (
    SemanticPairTransformerV7
)

from learning.dataset.semantic_pair_tokenizer_v7 import (
    SemanticPairTokenizerV7
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    BASE_DIR
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)

MODEL_PATH = (
    BASE_DIR
    / "ai_core"
    / "semantic_pair_transformer_v7.pt"
)

VOCABULARY_PATH = (
    BASE_DIR
    / "ai_core"
    / "semantic_pair_transformer_v7_vocabulary.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_SEQUENCE_LENGTH = 256
THRESHOLD = 0.5


# ============================================================
# DATASET LOADER
# ============================================================

def load_dataset():

    records = []

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            record = json.loads(line)

            if (
                "text_a" not in record
                or "text_b" not in record
                or "label" not in record
            ):
                raise ValueError(
                    f"Invalid record at line "
                    f"{line_number}"
                )

            records.append({
                "text_a": record["text_a"],
                "text_b": record["text_b"],
                "label": int(record["label"]),
            })

    return records


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu"
    )

    model = SemanticPairTransformerV7(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=checkpoint["embedding_dim"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"],
        feedforward_dim=checkpoint["feedforward_dim"],
        max_sequence_length=checkpoint[
            "max_sequence_length"
        ],
        dropout=checkpoint["dropout"],
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


# ============================================================
# PREDICTION
# ============================================================

def predict_pair(
    model,
    tokenizer,
    text_a,
    text_b
):

    encoded = tokenizer.encode_pair(
        text_a,
        text_b,
        max_length=MAX_SEQUENCE_LENGTH
    )

    token_ids = torch.tensor(
        [encoded["token_ids"]],
        dtype=torch.long
    )

    segment_ids = torch.tensor(
        [encoded["segment_ids"]],
        dtype=torch.long
    )

    attention_mask = torch.tensor(
        [encoded["attention_mask"]],
        dtype=torch.long
    )

    with torch.no_grad():

        logits = model(
            token_ids=token_ids,
            segment_ids=segment_ids,
            attention_mask=attention_mask
        )

        probability = torch.sigmoid(
            logits
        ).item()

    prediction = (
        1
        if probability >= THRESHOLD
        else 0
    )

    return prediction, probability


# ============================================================
# MAIN BENCHMARK
# ============================================================

def main():

    print("=" * 60)
    print("V7 SEMANTIC ROBUSTNESS BENCHMARK")
    print("=" * 60)

    print()

    # --------------------------------------------------------
    # Load tokenizer
    # --------------------------------------------------------

    tokenizer = SemanticPairTokenizerV7.load(
        VOCABULARY_PATH
    )

    print(
        "Vocabulary size:",
        len(tokenizer.token_to_id)
    )

    print(
        "<SEP> ID:",
        tokenizer.token_to_id["<SEP>"]
    )

    print()

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model()

    print("Model loaded successfully.")

    print()

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    records = load_dataset()

    total = len(records)

    same_total = sum(
        record["label"] == 1
        for record in records
    )

    different_total = sum(
        record["label"] == 0
        for record in records
    )

    print(
        "Total pairs     :",
        total
    )

    print(
        "SAME pairs      :",
        same_total
    )

    print(
        "DIFFERENT pairs :",
        different_total
    )

    print()

    # --------------------------------------------------------
    # Evaluation counters
    # --------------------------------------------------------

    correct = 0

    same_correct = 0
    different_correct = 0

    same_incorrect = 0
    different_incorrect = 0

    # --------------------------------------------------------
    # Pair results
    # --------------------------------------------------------

    print("=" * 60)
    print("PAIR RESULTS")
    print("=" * 60)

    for index, record in enumerate(
        records,
        start=1
    ):

        prediction, probability = predict_pair(
            model,
            tokenizer,
            record["text_a"],
            record["text_b"]
        )

        expected = record["label"]

        is_correct = (
            prediction == expected
        )

        if is_correct:
            correct += 1

        if expected == 1:

            if is_correct:
                same_correct += 1
            else:
                same_incorrect += 1

        else:

            if is_correct:
                different_correct += 1
            else:
                different_incorrect += 1

        expected_name = (
            "SAME"
            if expected == 1
            else "DIFFERENT"
        )

        predicted_name = (
            "SAME"
            if prediction == 1
            else "DIFFERENT"
        )

        status = (
            "PASS"
            if is_correct
            else "FAIL"
        )

        print(
            f"Pair {index:02d} | "
            f"Expected: {expected_name:<9} | "
            f"Predicted: {predicted_name:<9} | "
            f"Probability: {probability:.4f} | "
            f"{status}"
        )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    incorrect = total - correct

    accuracy = (
        correct / total
    ) * 100

    same_accuracy = (
        same_correct / same_total
    ) * 100

    different_accuracy = (
        different_correct / different_total
    ) * 100

    # --------------------------------------------------------
    # Final results
    # --------------------------------------------------------

    print()

    print("=" * 60)
    print("V7 ROBUSTNESS RESULTS")
    print("=" * 60)

    print(
        f"Total pairs       : {total}"
    )

    print(
        f"SAME pairs        : {same_total}"
    )

    print(
        f"DIFFERENT pairs   : {different_total}"
    )

    print(
        f"Correct           : {correct}"
    )

    print(
        f"Incorrect         : {incorrect}"
    )

    print(
        f"Overall accuracy  : {accuracy:.2f}%"
    )

    print(
        f"SAME accuracy     : {same_accuracy:.2f}%"
    )

    print(
        f"DIFFERENT accuracy: {different_accuracy:.2f}%"
    )

    print(
        f"Threshold         : {THRESHOLD}"
    )

    print()

    # --------------------------------------------------------
    # Final status
    # --------------------------------------------------------

    if accuracy >= 90.0:

        print(
            "V7 ROBUSTNESS STATUS: STRONG"
        )

    elif accuracy >= 80.0:

        print(
            "V7 ROBUSTNESS STATUS: ACCEPTABLE"
        )

    else:

        print(
            "V7 ROBUSTNESS STATUS: NEEDS IMPROVEMENT"
        )

    print()

    print(
        "SAME failures     :",
        same_incorrect
    )

    print(
        "DIFFERENT failures:",
        different_incorrect
    )


if __name__ == "__main__":
    main()