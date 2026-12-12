"""
Semantic Pair Transformer V7.4 Trainer

Purpose:
    Controlled entity-generalization experiment.

Training data:
    V7.2 training data
    +
    semantic_entity_generalization_v7_4.jsonl

Important:
    - Does NOT modify the protected evaluation benchmark.
    - Preserves V7.2 checkpoint.
    - Preserves V7.2 vocabulary.
    - No external AI APIs.
    - No synonym dictionary.
    - No hardcoded semantic rules.

Output:
    ai_core/semantic_pair_transformer_v7_4.pt
    ai_core/semantic_pair_transformer_v7_4_vocabulary.json
"""

import sys
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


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

SEED = 42

DEVICE = torch.device("cpu")

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.0003

MAX_SEQUENCE_LENGTH = 256


# ============================================================
# FILES
# ============================================================

BASE_VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_vocabulary_rebuilt.json"
)

BASE_SEMANTIC_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_pairs.jsonl"
)

PARAPHRASE_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "paraphrase_pairs.jsonl"
)

TARGETED_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_targeted_v3_pairs.jsonl"
)

POSITIVE_AUGMENTATION_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_positive_augmentation_v7_1.jsonl"
)

TARGETED_V7_2_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_targeted_v7_2_pairs.jsonl"
)

ENTITY_V7_4_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_entity_generalization_v7_4.jsonl"
)

OUTPUT_MODEL_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_4.pt"
)

OUTPUT_VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_4_vocabulary.json"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
torch.manual_seed(SEED)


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
                records.append(
                    json.loads(line)
                )

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in "
                    f"{file_path.name} "
                    f"at line {line_number}: "
                    f"{error}"
                )

    return records


# ============================================================
# RECORD NORMALIZATION
# ============================================================

def normalize_record(record):
    """
    Supports:

        sentence_a / sentence_b

    and:

        text_a / text_b

    Supports labels:

        1 / 0

        "SAME" / "DIFFERENT"
    """

    sentence_a = record.get(
        "sentence_a",
        record.get("text_a"),
    )

    sentence_b = record.get(
        "sentence_b",
        record.get("text_b"),
    )

    if sentence_a is None:
        raise ValueError(
            f"Missing sentence_a/text_a "
            f"in record: {record}"
        )

    if sentence_b is None:
        raise ValueError(
            f"Missing sentence_b/text_b "
            f"in record: {record}"
        )

    if "label" not in record:
        raise ValueError(
            f"Missing label in record: {record}"
        )

    label = record["label"]

    # --------------------------------------------------------
    # STRING LABELS
    # --------------------------------------------------------

    if isinstance(label, str):

        normalized_label = label.strip().upper()

        if normalized_label == "SAME":
            label = 1

        elif normalized_label == "DIFFERENT":
            label = 0

        else:
            raise ValueError(
                f"Unknown string label "
                f"'{label}' in record: {record}"
            )

    # --------------------------------------------------------
    # NUMERIC LABELS
    # --------------------------------------------------------

    else:

        try:
            label = int(label)

        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid label '{label}' "
                f"in record: {record}"
            )

        if label not in (0, 1):
            raise ValueError(
                f"Numeric label must be 0 or 1, "
                f"got {label}"
            )

    return {
        "sentence_a": str(sentence_a),
        "sentence_b": str(sentence_b),
        "label": label,
    }


# ============================================================
# TRAINING DATA LOADING
# ============================================================

def load_training_data():

    files = [
        BASE_SEMANTIC_FILE,
        PARAPHRASE_FILE,
        TARGETED_FILE,
        POSITIVE_AUGMENTATION_FILE,
        TARGETED_V7_2_FILE,
        ENTITY_V7_4_FILE,
    ]

    all_records = []

    print()
    print("=" * 72)
    print("DATASET LOADING")
    print("=" * 72)

    for file_path in files:

        raw_records = load_jsonl(
            file_path
        )

        records = [
            normalize_record(record)
            for record in raw_records
        ]

        all_records.extend(records)

        same_count = sum(
            record["label"] == 1
            for record in records
        )

        different_count = sum(
            record["label"] == 0
            for record in records
        )

        print()
        print(file_path.name)
        print(f"Records   : {len(records)}")
        print(f"SAME      : {same_count}")
        print(f"DIFFERENT : {different_count}")

    return all_records


# ============================================================
# DATASET
# ============================================================

class SemanticPairDataset(Dataset):

    def __init__(
        self,
        records,
        tokenizer,
    ):

        self.records = records
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        encoded = self.tokenizer.encode_pair(
            record["sentence_a"],
            record["sentence_b"],
            max_length=MAX_SEQUENCE_LENGTH,
        )

        return {
            "token_ids": torch.tensor(
                encoded["token_ids"],
                dtype=torch.long,
            ),
            "segment_ids": torch.tensor(
                encoded["segment_ids"],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                encoded["attention_mask"],
                dtype=torch.long,
            ),
            "label": torch.tensor(
                record["label"],
                dtype=torch.float32,
            ),
        }


# ============================================================
# COLLATE FUNCTION
# ============================================================

def collate_batch(batch):

    token_ids = torch.stack(
        [
            item["token_ids"]
            for item in batch
        ]
    )

    segment_ids = torch.stack(
        [
            item["segment_ids"]
            for item in batch
        ]
    )

    attention_mask = torch.stack(
        [
            item["attention_mask"]
            for item in batch
        ]
    )

    labels = torch.stack(
        [
            item["label"]
            for item in batch
        ]
    )

    return (
        token_ids,
        segment_ids,
        attention_mask,
        labels,
    )


# ============================================================
# MODEL CREATION
# ============================================================

def create_model(vocab_size):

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

    return model.to(DEVICE)


# ============================================================
# TRAINING
# ============================================================

def train():

    print()
    print("=" * 72)
    print("SEMANTIC PAIR TRANSFORMER V7.4")
    print("=" * 72)

    print()
    print(
        "Purpose             : "
        "Entity Generalization Experiment"
    )

    print(
        "Device              :",
        DEVICE,
    )

    print(
        "Batch size          :",
        BATCH_SIZE,
    )

    print(
        "Epochs              :",
        EPOCHS,
    )

    print(
        "Learning rate       :",
        LEARNING_RATE,
    )

    print(
        "Random seed         :",
        SEED,
    )

    print(
        "Protected benchmark : NOT USED"
    )

    print()

    # ========================================================
    # TOKENIZER
    # ========================================================

    tokenizer = (
        SemanticPairTokenizerV7
        .build_from_vocabulary_file(
            BASE_VOCABULARY_FILE
        )
    )

    vocab_size = len(
        tokenizer.token_to_id
    )

    print(
        "Vocabulary size     :",
        vocab_size,
    )

    # ========================================================
    # DATA
    # ========================================================

    records = load_training_data()

    same_count = sum(
        record["label"] == 1
        for record in records
    )

    different_count = sum(
        record["label"] == 0
        for record in records
    )

    print()
    print("=" * 72)
    print("FINAL TRAINING DATASET")
    print("=" * 72)

    print()
    print(
        "Total records       :",
        len(records),
    )

    print(
        "SAME                :",
        same_count,
    )

    print(
        "DIFFERENT           :",
        different_count,
    )

    # ========================================================
    # DATASET
    # ========================================================

    dataset = SemanticPairDataset(
        records,
        tokenizer,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_batch,
    )

    # ========================================================
    # MODEL
    # ========================================================

    model = create_model(
        vocab_size
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        "Model parameters    :",
        f"{parameter_count:,}",
    )

    # ========================================================
    # LOSS
    # ========================================================

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # ========================================================
    # TRAINING
    # ========================================================

    print()
    print("=" * 72)
    print("TRAINING")
    print("=" * 72)

    final_loss = None
    final_accuracy = None

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for (
            token_ids,
            segment_ids,
            attention_mask,
            labels,
        ) in loader:

            token_ids = token_ids.to(
                DEVICE
            )

            segment_ids = segment_ids.to(
                DEVICE
            )

            attention_mask = (
                attention_mask.to(DEVICE)
            )

            labels = labels.to(
                DEVICE
            )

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

            predictions = (
                torch.sigmoid(logits)
                >= 0.5
            ).float()

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        average_loss = (
            total_loss / total
        )

        accuracy = (
            correct / total * 100
        )

        final_loss = average_loss
        final_accuracy = accuracy

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {average_loss:.6f} | "
            f"Accuracy: {accuracy:.2f}%"
        )

    # ========================================================
    # SAVE MODEL
    # ========================================================

    torch.save(
        model.state_dict(),
        OUTPUT_MODEL_FILE,
    )

    # ========================================================
    # SAVE VOCABULARY
    # ========================================================

    vocabulary_data = {
        "version": "7.4",
        "vocabulary_size": vocab_size,
        "token_to_id": tokenizer.token_to_id,
        "id_to_token": {
            str(index): token
            for token, index
            in tokenizer.token_to_id.items()
        },
    }

    with open(
        OUTPUT_VOCABULARY_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            vocabulary_data,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # ========================================================
    # FINAL
    # ========================================================

    print()
    print("=" * 72)
    print("TRAINING COMPLETE")
    print("=" * 72)

    print()
    print(
        "Final loss          :",
        f"{final_loss:.6f}",
    )

    print(
        "Final accuracy      :",
        f"{final_accuracy:.2f}%",
    )

    print(
        "Model saved         :",
        OUTPUT_MODEL_FILE,
    )

    print(
        "Vocabulary saved    :",
        OUTPUT_VOCABULARY_FILE,
    )

    print()
    print(
        "V7.2 checkpoint preserved."
    )

    print(
        "Protected benchmark preserved."
    )

    print(
        "No external AI API used."
    )

    print("=" * 72)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    train()