import sys
import json
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from ai_core.semantic_pair_transformer_v7 import (
    SemanticPairTransformerV7,
)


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
# FILES
# ============================================================

BENCHMARK_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)

V7_5_CHECKPOINT = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_5.pt"
)

V7_5_VOCABULARY = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_5_vocabulary.json"
)

V7_6_CHECKPOINT = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_6.pt"
)

V7_6_VOCABULARY = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_6_vocabulary.json"
)


# ============================================================
# DIRECT TOKENIZER
# ============================================================

class DirectPairTokenizer:

    def __init__(self, token_to_id):
        self.token_to_id = token_to_id

        self.pad_id = token_to_id["<PAD>"]
        self.unk_id = token_to_id["<UNK>"]
        self.bos_id = token_to_id["<BOS>"]
        self.eos_id = token_to_id["<EOS>"]
        self.sep_id = token_to_id["<SEP>"]

    def encode_text(self, text):
        tokens = text.lower().strip().split()

        return [
            self.token_to_id.get(
                token,
                self.unk_id,
            )
            for token in tokens
        ]

    def encode_pair(
        self,
        sentence_a,
        sentence_b,
    ):
        tokens_a = self.encode_text(sentence_a)
        tokens_b = self.encode_text(sentence_b)

        token_ids = (
            [self.bos_id]
            + tokens_a
            + [self.sep_id]
            + tokens_b
            + [self.eos_id]
        )

        segment_ids = (
            [0] * (len(tokens_a) + 2)
            + [1] * (len(tokens_b) + 1)
        )

        attention_mask = [1] * len(token_ids)

        if len(token_ids) > MAX_SEQUENCE_LENGTH:
            token_ids = token_ids[:MAX_SEQUENCE_LENGTH]
            segment_ids = segment_ids[:MAX_SEQUENCE_LENGTH]
            attention_mask = attention_mask[
                :MAX_SEQUENCE_LENGTH
            ]

        padding = (
            MAX_SEQUENCE_LENGTH
            - len(token_ids)
        )

        token_ids += [self.pad_id] * padding
        segment_ids += [0] * padding
        attention_mask += [0] * padding

        return {
            "token_ids": token_ids,
            "segment_ids": segment_ids,
            "attention_mask": attention_mask,
        }


# ============================================================
# LOAD BENCHMARK
# ============================================================

def load_benchmark():

    records = []

    with open(
        BENCHMARK_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            record = json.loads(line)

            if (
                "text_a" in record
                and "text_b" in record
            ):
                sentence_a = record["text_a"]
                sentence_b = record["text_b"]

            elif (
                "sentence_a" in record
                and "sentence_b" in record
            ):
                sentence_a = record["sentence_a"]
                sentence_b = record["sentence_b"]

            else:
                raise ValueError(
                    f"Unsupported keys: "
                    f"{list(record.keys())}"
                )

            label = record["label"]

            if isinstance(label, str):
                label = label.upper()

            elif isinstance(label, (int, float)):
                label = (
                    "SAME"
                    if int(label) == 1
                    else "DIFFERENT"
                )

            records.append(
                {
                    "sentence_a": sentence_a,
                    "sentence_b": sentence_b,
                    "label": label,
                }
            )

    return records


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(
    checkpoint_file,
    vocabulary_file,
):

    with open(
        vocabulary_file,
        "r",
        encoding="utf-8",
    ) as file:
        vocabulary = json.load(file)

    model = SemanticPairTransformerV7(
        vocab_size=vocabulary["vocabulary_size"],
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
        num_segments=2,
    )

    checkpoint = torch.load(
        checkpoint_file,
        map_location=DEVICE,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )
    else:
        model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    tokenizer = DirectPairTokenizer(
        vocabulary["token_to_id"]
    )

    return model, tokenizer


# ============================================================
# PREDICT
# ============================================================

def predict(
    model,
    tokenizer,
    sentence_a,
    sentence_b,
):

    encoded = tokenizer.encode_pair(
        sentence_a,
        sentence_b,
    )

    token_ids = torch.tensor(
        encoded["token_ids"],
        dtype=torch.long,
    ).unsqueeze(0)

    segment_ids = torch.tensor(
        encoded["segment_ids"],
        dtype=torch.long,
    ).unsqueeze(0)

    attention_mask = torch.tensor(
        encoded["attention_mask"],
        dtype=torch.long,
    ).unsqueeze(0)

    with torch.no_grad():

        logit = model(
            token_ids,
            segment_ids,
            attention_mask,
        )

        probability = torch.sigmoid(
            logit
        ).item()

    prediction = (
        "SAME"
        if probability >= 0.5
        else "DIFFERENT"
    )

    return prediction, probability


# ============================================================
# SUMMARY
# ============================================================

def summarize(
    name,
    results,
):

    same_probs = [
        probability
        for label, probability in results
        if label == "SAME"
    ]

    different_probs = [
        probability
        for label, probability in results
        if label == "DIFFERENT"
    ]

    print()
    print("=" * 72)
    print(f"{name} DISTRIBUTION")
    print("=" * 72)

    print(
        f"Predicted SAME: "
        f"{len(same_probs)}/{len(results)}"
    )

    print(
        f"Predicted DIFFERENT: "
        f"{len(different_probs)}/{len(results)}"
    )

    if same_probs:
        print(
            f"Average P(SAME) when predicted SAME: "
            f"{sum(same_probs) / len(same_probs):.4f}"
        )

    if different_probs:
        print(
            f"Average P(SAME) when predicted DIFFERENT: "
            f"{sum(different_probs) / len(different_probs):.4f}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print("V7.5 vs V7.6 COLLAPSE DIAGNOSTIC")
    print("=" * 72)

    print()
    print("Training: NO")
    print("Protected benchmark: READ ONLY")
    print("Checkpoints: READ ONLY")

    benchmark = load_benchmark()

    print()
    print(
        f"Benchmark records: {len(benchmark)}"
    )

    # --------------------------------------------------------
    # Load V7.5
    # --------------------------------------------------------

    v7_5_model, v7_5_tokenizer = load_model(
        V7_5_CHECKPOINT,
        V7_5_VOCABULARY,
    )

    # --------------------------------------------------------
    # Load V7.6
    # --------------------------------------------------------

    v7_6_model, v7_6_tokenizer = load_model(
        V7_6_CHECKPOINT,
        V7_6_VOCABULARY,
    )

    v7_5_results = []
    v7_6_results = []

    v7_5_same_correct = 0
    v7_6_same_correct = 0

    v7_5_different_correct = 0
    v7_6_different_correct = 0

    print()
    print("=" * 72)
    print("PAIR-BY-PAIR COMPARISON")
    print("=" * 72)

    for index, record in enumerate(
        benchmark,
        start=1,
    ):

        sentence_a = record["sentence_a"]
        sentence_b = record["sentence_b"]
        expected = record["label"]

        v7_5_prediction, v7_5_probability = predict(
            v7_5_model,
            v7_5_tokenizer,
            sentence_a,
            sentence_b,
        )

        v7_6_prediction, v7_6_probability = predict(
            v7_6_model,
            v7_6_tokenizer,
            sentence_a,
            sentence_b,
        )

        v7_5_results.append(
            (
                v7_5_prediction,
                v7_5_probability,
            )
        )

        v7_6_results.append(
            (
                v7_6_prediction,
                v7_6_probability,
            )
        )

        if (
            expected == "SAME"
            and v7_5_prediction == expected
        ):
            v7_5_same_correct += 1

        if (
            expected == "SAME"
            and v7_6_prediction == expected
        ):
            v7_6_same_correct += 1

        if (
            expected == "DIFFERENT"
            and v7_5_prediction == expected
        ):
            v7_5_different_correct += 1

        if (
            expected == "DIFFERENT"
            and v7_6_prediction == expected
        ):
            v7_6_different_correct += 1

        changed_prediction = (
            v7_5_prediction
            != v7_6_prediction
        )

        marker = "*" if changed_prediction else " "

        print(
            f"{marker}[{index:02d}] "
            f"Expected={expected:<10} "
            f"V7.5={v7_5_prediction:<10} "
            f"P={v7_5_probability:.4f} | "
            f"V7.6={v7_6_prediction:<10} "
            f"P={v7_6_probability:.4f}"
        )

    summarize(
        "V7.5",
        v7_5_results,
    )

    summarize(
        "V7.6",
        v7_6_results,
    )

    # ========================================================
    # CLASS-SPECIFIC COMPARISON
    # ========================================================

    print()
    print("=" * 72)
    print("CLASS-SPECIFIC COMPARISON")
    print("=" * 72)

    print()
    print(
        f"SAME accuracy:"
    )

    print(
        f"V7.5: "
        f"{v7_5_same_correct}/24 "
        f"= {v7_5_same_correct / 24 * 100:.2f}%"
    )

    print(
        f"V7.6: "
        f"{v7_6_same_correct}/24 "
        f"= {v7_6_same_correct / 24 * 100:.2f}%"
    )

    print()
    print(
        f"DIFFERENT accuracy:"
    )

    print(
        f"V7.5: "
        f"{v7_5_different_correct}/16 "
        f"= {v7_5_different_correct / 16 * 100:.2f}%"
    )

    print(
        f"V7.6: "
        f"{v7_6_different_correct}/16 "
        f"= {v7_6_different_correct / 16 * 100:.2f}%"
    )

    print()
    print("=" * 72)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 72)

    print()
    print("No training performed.")
    print("No checkpoint modified.")
    print("Protected benchmark was read-only.")


if __name__ == "__main__":
    main()