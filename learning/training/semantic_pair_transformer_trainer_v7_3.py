import sys
from pathlib import Path

# ============================================================
# Project Root / Import Path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import json
import random

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7
from learning.dataset.semantic_pair_tokenizer_v7 import SemanticPairTokenizerV7


# ============================================================
# Paths
# ============================================================

BASE_VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_vocabulary_rebuilt.json"
)

SEMANTIC_PAIRS_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_pairs.jsonl"
)

PARAPHRASE_PAIRS_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "paraphrase_pairs.jsonl"
)

TARGETED_V3_PAIRS_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_targeted_v3_pairs.jsonl"
)

POSITIVE_AUGMENTATION_V7_1_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_positive_augmentation_v7_1.jsonl"
)

TARGETED_V7_2_PAIRS_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_targeted_v7_2_pairs.jsonl"
)

OUTPUT_MODEL_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_3.pt"
)

OUTPUT_VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_3_vocabulary.json"
)


# ============================================================
# Configuration
# ============================================================

SEED = 42

BATCH_SIZE = 16

# V7.2:
#   260 records × 30 epochs = 7800 record presentations
#
# V7.3:
#   520 symmetric records × 15 epochs = 7800 record presentations
#
# This keeps total training exposure approximately controlled.

EPOCHS = 15

LEARNING_RATE = 0.0003

MAX_SEQUENCE_LENGTH = 256

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
DROPOUT = 0.1

DEVICE = torch.device("cpu")


# ============================================================
# Reproducibility
# ============================================================

random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# Dataset Loading
# ============================================================

def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line "
                    f"{line_number}: {exc}"
                )

            # ------------------------------------------------
            # Support both dataset formats
            #
            # Format 1:
            #   text_a
            #   text_b
            #
            # Format 2:
            #   sentence_a
            #   sentence_b
            # ------------------------------------------------

            if "text_a" in record and "text_b" in record:

                text_a = record["text_a"]
                text_b = record["text_b"]

            elif "sentence_a" in record and "sentence_b" in record:

                text_a = record["sentence_a"]
                text_b = record["sentence_b"]

            else:

                raise ValueError(
                    f"Missing pair fields in {path} at line "
                    f"{line_number}. Expected either "
                    f"'text_a'/'text_b' or "
                    f"'sentence_a'/'sentence_b'."
                )

            # ------------------------------------------------
            # Label
            # ------------------------------------------------

            if "label" not in record:

                raise ValueError(
                    f"Missing 'label' in {path} at line "
                    f"{line_number}"
                )

            raw_label = record["label"]

            if isinstance(raw_label, str):

                label_name = raw_label.strip().upper()

                if label_name == "SAME":

                    label = 1

                elif label_name == "DIFFERENT":

                    label = 0

                else:

                    raise ValueError(
                        f"Unknown label '{raw_label}' in {path} "
                        f"at line {line_number}"
                    )

            else:

                label = int(raw_label)

                if label not in (0, 1):

                    raise ValueError(
                        f"Label must be 0 or 1 in {path} "
                        f"at line {line_number}"
                    )

            records.append(
                {
                    "text_a": str(text_a),
                    "text_b": str(text_b),
                    "label": label,
                }
            )

    return records


# ============================================================
# Build Original V7.2 Training Set
# ============================================================

def build_original_training_records():

    source_files = [
        SEMANTIC_PAIRS_FILE,
        PARAPHRASE_PAIRS_FILE,
        TARGETED_V3_PAIRS_FILE,
        POSITIVE_AUGMENTATION_V7_1_FILE,
        TARGETED_V7_2_PAIRS_FILE,
    ]

    records = []

    for path in source_files:

        loaded = load_jsonl(path)

        print(
            f"Loaded {len(loaded):>3} records from "
            f"{path.relative_to(PROJECT_ROOT)}"
        )

        records.extend(loaded)

    return records


# ============================================================
# Symmetric Pair Expansion
# ============================================================

def build_symmetric_training_records(original_records):
    """
    For every training pair:

        A -> B
        B -> A

    Both receive the same label.

    This explicitly teaches the model that semantic
    classification should not depend on pair ordering.
    """

    symmetric_records = []

    for record in original_records:

        text_a = record["text_a"]
        text_b = record["text_b"]
        label = record["label"]

        # ----------------------------------------------------
        # Original direction
        # ----------------------------------------------------

        symmetric_records.append(
            {
                "text_a": text_a,
                "text_b": text_b,
                "label": label,
            }
        )

        # ----------------------------------------------------
        # Reversed direction
        # ----------------------------------------------------

        symmetric_records.append(
            {
                "text_a": text_b,
                "text_b": text_a,
                "label": label,
            }
        )

    return symmetric_records


# ============================================================
# Dataset
# ============================================================

class SemanticPairDataset(Dataset):

    def __init__(self, records, tokenizer):

        self.records = records
        self.tokenizer = tokenizer

        self.encoded_records = []

        for record in records:

            encoded = tokenizer.encode_pair(
                record["text_a"],
                record["text_b"],
                max_length=MAX_SEQUENCE_LENGTH,
            )

            self.encoded_records.append(
                {
                    "token_ids": encoded["token_ids"],
                    "segment_ids": encoded["segment_ids"],
                    "attention_mask": encoded["attention_mask"],
                    "label": float(record["label"]),
                }
            )

    def __len__(self):

        return len(self.encoded_records)

    def __getitem__(self, index):

        return self.encoded_records[index]


# ============================================================
# Collate Function
# ============================================================

def collate_batch(batch):

    max_length = max(
        len(item["token_ids"])
        for item in batch
    )

    max_length = min(
        max_length,
        MAX_SEQUENCE_LENGTH,
    )

    token_ids_batch = []
    segment_ids_batch = []
    attention_masks_batch = []
    labels_batch = []

    for item in batch:

        token_ids = item["token_ids"][:max_length]
        segment_ids = item["segment_ids"][:max_length]
        attention_mask = item["attention_mask"][:max_length]

        padding_length = max_length - len(token_ids)

        if padding_length > 0:

            token_ids = (
                token_ids
                + [0] * padding_length
            )

            segment_ids = (
                segment_ids
                + [0] * padding_length
            )

            attention_mask = (
                attention_mask
                + [0] * padding_length
            )

        token_ids_batch.append(token_ids)
        segment_ids_batch.append(segment_ids)
        attention_masks_batch.append(attention_mask)
        labels_batch.append(item["label"])

    return {
        "token_ids": torch.tensor(
            token_ids_batch,
            dtype=torch.long,
        ),
        "segment_ids": torch.tensor(
            segment_ids_batch,
            dtype=torch.long,
        ),
        "attention_mask": torch.tensor(
            attention_masks_batch,
            dtype=torch.long,
        ),
        "labels": torch.tensor(
            labels_batch,
            dtype=torch.float32,
        ),
    }


# ============================================================
# Vocabulary Saving
# ============================================================

def save_vocabulary(tokenizer, output_path):

    vocabulary = tokenizer.token_to_id

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            vocabulary,
            file,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================
# Accuracy
# ============================================================

def calculate_accuracy(logits, labels):

    predictions = (logits > 0).float()

    correct = (
        predictions == labels
    ).sum().item()

    total = labels.numel()

    return correct, total


# ============================================================
# Main Training
# ============================================================

def main():

    print("=" * 70)
    print("Semantic Pair Transformer V7.3 Training")
    print("=" * 70)

    print()
    print("Experiment:")
    print("  Symmetric Pair Training")

    print()
    print("Goal:")
    print("  Teach order-invariant semantic pair classification")

    print()
    print("Protected evaluation datasets:")
    print("  NOT USED")
    print("  - unseen_paraphrase_pairs.jsonl")
    print("  - semantic_robustness_v7.jsonl")

    print()

    # ========================================================
    # Load Original Training Records
    # ========================================================

    original_records = (
        build_original_training_records()
    )

    original_same = sum(
        1
        for record in original_records
        if record["label"] == 1
    )

    original_different = sum(
        1
        for record in original_records
        if record["label"] == 0
    )

    print()
    print("-" * 70)
    print("Original Training Set")
    print("-" * 70)

    print(
        f"Total records : {len(original_records)}"
    )

    print(
        f"SAME          : {original_same}"
    )

    print(
        f"DIFFERENT     : {original_different}"
    )

    # ========================================================
    # Create Symmetric Training Set
    # ========================================================

    symmetric_records = (
        build_symmetric_training_records(
            original_records
        )
    )

    symmetric_same = sum(
        1
        for record in symmetric_records
        if record["label"] == 1
    )

    symmetric_different = sum(
        1
        for record in symmetric_records
        if record["label"] == 0
    )

    print()
    print("-" * 70)
    print("Symmetric Training Set")
    print("-" * 70)

    print(
        f"Original pairs       : {len(original_records)}"
    )

    print(
        f"Symmetric views      : {len(symmetric_records)}"
    )

    print(
        f"SAME                 : {symmetric_same}"
    )

    print(
        f"DIFFERENT            : {symmetric_different}"
    )

    # ========================================================
    # Controlled Exposure Calculation
    # ========================================================

    original_exposure = (
        len(original_records) * 30
    )

    symmetric_exposure = (
        len(symmetric_records) * EPOCHS
    )

    print()
    print("-" * 70)
    print("Controlled Training Exposure")
    print("-" * 70)

    print(
        f"V7.2 equivalent exposure : "
        f"{original_exposure}"
    )

    print(
        f"V7.3 planned exposure    : "
        f"{symmetric_exposure}"
    )

    # ========================================================
    # Build Tokenizer
    # ========================================================

    print()
    print("-" * 70)
    print("Building Tokenizer")
    print("-" * 70)

    tokenizer = (
        SemanticPairTokenizerV7.build_from_vocabulary_file(
            BASE_VOCABULARY_FILE
        )
    )

    print(
        f"Tokenizer vocabulary size: "
        f"{len(tokenizer.token_to_id)}"
    )

    # ========================================================
    # Dataset
    # ========================================================

    dataset = SemanticPairDataset(
        symmetric_records,
        tokenizer,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_batch,
    )

    # ========================================================
    # Model
    # ========================================================

    print()
    print("-" * 70)
    print("Building Model")
    print("-" * 70)

    model = SemanticPairTransformerV7(
        vocab_size=len(tokenizer.token_to_id),
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
        num_segments=2,
    )

    model.to(DEVICE)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"Parameters: {parameter_count:,}"
    )

    print(
        f"Device    : {DEVICE}"
    )

    # ========================================================
    # Loss + Optimizer
    # ========================================================

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # ========================================================
    # Training
    # ========================================================

    print()
    print("=" * 70)
    print("Training")
    print("=" * 70)

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        model.train()

        total_loss = 0.0
        total_correct = 0
        total_examples = 0

        for batch in dataloader:

            token_ids = batch[
                "token_ids"
            ].to(DEVICE)

            segment_ids = batch[
                "segment_ids"
            ].to(DEVICE)

            attention_mask = batch[
                "attention_mask"
            ].to(DEVICE)

            labels = batch[
                "labels"
            ].to(DEVICE)

            optimizer.zero_grad()

            logits = model(
                token_ids,
                segment_ids,
                attention_mask,
            )

            loss = criterion(
                logits,
                labels,
            )

            loss.backward()

            optimizer.step()

            total_loss += (
                loss.item()
                * labels.size(0)
            )

            correct, total = (
                calculate_accuracy(
                    logits.detach(),
                    labels,
                )
            )

            total_correct += correct
            total_examples += total

        epoch_loss = (
            total_loss
            / total_examples
        )

        epoch_accuracy = (
            total_correct
            / total_examples
        ) * 100.0

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {epoch_loss:.6f} | "
            f"Accuracy: {epoch_accuracy:.2f}%"
        )

    # ========================================================
    # Save Model
    # ========================================================

    print()
    print("-" * 70)
    print("Saving Model")
    print("-" * 70)

    torch.save(
        model.state_dict(),
        OUTPUT_MODEL_FILE,
    )

    print(
        f"Model saved: "
        f"{OUTPUT_MODEL_FILE.relative_to(PROJECT_ROOT)}"
    )

    # ========================================================
    # Save Vocabulary
    # ========================================================

    save_vocabulary(
        tokenizer,
        OUTPUT_VOCABULARY_FILE,
    )

    print(
        f"Vocabulary saved: "
        f"{OUTPUT_VOCABULARY_FILE.relative_to(PROJECT_ROOT)}"
    )

    # ========================================================
    # Final Summary
    # ========================================================

    print()
    print("=" * 70)
    print("V7.3 TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"Original pairs       : "
        f"{len(original_records)}"
    )

    print(
        f"Symmetric views      : "
        f"{len(symmetric_records)}"
    )

    print(
        f"SAME                 : "
        f"{symmetric_same}"
    )

    print(
        f"DIFFERENT            : "
        f"{symmetric_different}"
    )

    print(
        f"Epochs               : "
        f"{EPOCHS}"
    )

    print(
        f"Batch size           : "
        f"{BATCH_SIZE}"
    )

    print(
        f"Learning rate        : "
        f"{LEARNING_RATE}"
    )

    print(
        f"Parameters           : "
        f"{parameter_count:,}"
    )

    print(
        f"Device               : "
        f"{DEVICE}"
    )

    print()
    print(
        "Protected benchmark was NOT used during training."
    )

    print(
        "V7, V7.1 and V7.2 checkpoints remain untouched."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()