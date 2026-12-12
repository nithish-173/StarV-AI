import sys
import json
import random
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from ai_core.semantic_pair_transformer_v7 import (
    SemanticPairTransformerV7,
)


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

SEED = 42
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.0003

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 256
DROPOUT = 0.1

BASE_VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_5_vocabulary.json"
)

OUTPUT_VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_6b_vocabulary.json"
)

OUTPUT_CHECKPOINT_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_6b.pt"
)


# ============================================================
# TRAINING DATA
# ============================================================

BASE_FILES = [
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_pairs.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "paraphrase_pairs.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_targeted_v3_pairs.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_positive_augmentation_v7_1.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_targeted_v7_2_pairs.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_entity_generalization_v7_4.jsonl",

    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_relation_equivalence_v7_5.jsonl",
]


# ============================================================
# SEED
# ============================================================

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# LABEL NORMALIZATION
# ============================================================

def normalize_label(label):
    if isinstance(label, str):
        normalized = label.strip().upper()

        if normalized in {"SAME", "DIFFERENT"}:
            return normalized

        raise ValueError(
            f"Unsupported label: {label}"
        )

    if isinstance(label, (int, float)):
        return (
            "SAME"
            if int(label) == 1
            else "DIFFERENT"
        )

    raise ValueError(
        f"Unsupported label type: {type(label)}"
    )


# ============================================================
# LOAD DATASET
# ============================================================

def load_base_dataset():

    all_records = []

    for file_path in BASE_FILES:

        with open(
            file_path,
            "r",
            encoding="utf-8",
        ) as file:

            file_records = []

            for line in file:

                line = line.strip()

                if not line:
                    continue

                file_records.append(
                    json.loads(line)
                )

        print(
            f"Loaded {len(file_records):3d} pairs "
            f"from {file_path.name}"
        )

        all_records.extend(file_records)

    normalized = []

    for record in all_records:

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
                "Unsupported dataset record format.\n"
                f"Available keys: {list(record.keys())}"
            )

        normalized.append(
            {
                "sentence_a": sentence_a,
                "sentence_b": sentence_b,
                "label": normalize_label(
                    record["label"]
                ),
            }
        )

    return normalized


# ============================================================
# SAME-ONLY SYMMETRY AUGMENTATION
# ============================================================

def create_same_only_symmetric_dataset(
    base_records
):

    augmented = list(base_records)

    same_count = 0
    different_count = 0

    for record in base_records:

        if record["label"] == "SAME":

            same_count += 1

            augmented.append(
                {
                    "sentence_a": record["sentence_b"],
                    "sentence_b": record["sentence_a"],
                    "label": "SAME",
                }
            )

        else:
            different_count += 1

    return (
        augmented,
        same_count,
        different_count,
    )


# ============================================================
# VOCABULARY
# ============================================================

def load_vocabulary():

    with open(
        BASE_VOCABULARY_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        vocabulary = json.load(file)

    return vocabulary


# ============================================================
# TOKENIZER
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

        tokens = (
            text
            .lower()
            .strip()
            .split()
        )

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

        tokens_a = self.encode_text(
            sentence_a
        )

        tokens_b = self.encode_text(
            sentence_b
        )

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

        attention_mask = [
            1
        ] * len(token_ids)

        if len(token_ids) > MAX_SEQUENCE_LENGTH:

            token_ids = token_ids[
                :MAX_SEQUENCE_LENGTH
            ]

            segment_ids = segment_ids[
                :MAX_SEQUENCE_LENGTH
            ]

            attention_mask = attention_mask[
                :MAX_SEQUENCE_LENGTH
            ]

        padding = (
            MAX_SEQUENCE_LENGTH
            - len(token_ids)
        )

        token_ids += [
            self.pad_id
        ] * padding

        segment_ids += [
            0
        ] * padding

        attention_mask += [
            0
        ] * padding

        return {
            "token_ids": token_ids,
            "segment_ids": segment_ids,
            "attention_mask": attention_mask,
        }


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
        )

        label = (
            1.0
            if record["label"] == "SAME"
            else 0.0
        )

        return (
            torch.tensor(
                encoded["token_ids"],
                dtype=torch.long,
            ),
            torch.tensor(
                encoded["segment_ids"],
                dtype=torch.long,
            ),
            torch.tensor(
                encoded["attention_mask"],
                dtype=torch.long,
            ),
            torch.tensor(
                label,
                dtype=torch.float32,
            ),
        )


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    print("=" * 72)
    print("V7.6b SAME-ONLY SYMMETRY INTERVENTION TRAINING")
    print("=" * 72)

    print()
    print(f"Device: {DEVICE}")
    print(f"Seed: {SEED}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")

    # --------------------------------------------------------
    # LOAD BASE DATA
    # --------------------------------------------------------

    base_records = load_base_dataset()

    base_same = sum(
        record["label"] == "SAME"
        for record in base_records
    )

    base_different = sum(
        record["label"] == "DIFFERENT"
        for record in base_records
    )

    print()
    print(
        f"Base dataset: "
        f"{len(base_records)} "
        f"(SAME={base_same}, "
        f"DIFFERENT={base_different})"
    )

    # --------------------------------------------------------
    # SAME-ONLY SYMMETRY
    # --------------------------------------------------------

    training_records, reversed_same, skipped_different = (
        create_same_only_symmetric_dataset(
            base_records
        )
    )

    training_same = sum(
        record["label"] == "SAME"
        for record in training_records
    )

    training_different = sum(
        record["label"] == "DIFFERENT"
        for record in training_records
    )

    print()
    print(
        "SAME-only symmetry augmentation:"
    )

    print(
        f"Reversed SAME pairs added: "
        f"{reversed_same}"
    )

    print(
        f"Reversed DIFFERENT pairs added: "
        f"{skipped_different}"
    )

    print()
    print(
        f"Training dataset: "
        f"{len(training_records)} "
        f"(SAME={training_same}, "
        f"DIFFERENT={training_different})"
    )

    print(
        "Symmetry multiplier: "
        f"{len(training_records) / len(base_records):.2f}x"
    )

    # --------------------------------------------------------
    # VOCABULARY
    # --------------------------------------------------------

    vocabulary = load_vocabulary()

    token_to_id = vocabulary["token_to_id"]

    vocabulary_size = vocabulary[
        "vocabulary_size"
    ]

    print()
    print(
        f"Vocabulary size: "
        f"{vocabulary_size}"
    )

    print(
        f"<SEP>: "
        f"{token_to_id['<SEP>']}"
    )

    tokenizer = DirectPairTokenizer(
        token_to_id
    )

    # --------------------------------------------------------
    # DATASET / DATALOADER
    # --------------------------------------------------------

    dataset = SemanticPairDataset(
        training_records,
        tokenizer,
    )

    generator = torch.Generator()

    generator.manual_seed(SEED)

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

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

    model.to(DEVICE)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"Model parameters: "
        f"{parameter_count:,}"
    )

    # --------------------------------------------------------
    # LOSS / OPTIMIZER
    # --------------------------------------------------------

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    print()
    print("-" * 72)
    print("TRAINING")
    print("-" * 72)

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
        ) in dataloader:

            token_ids = token_ids.to(
                DEVICE
            )

            segment_ids = segment_ids.to(
                DEVICE
            )

            attention_mask = (
                attention_mask.to(
                    DEVICE
                )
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

            probabilities = torch.sigmoid(
                logits
            )

            predictions = (
                probabilities >= 0.5
            ).float()

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        epoch_loss = (
            total_loss / total
        )

        epoch_accuracy = (
            correct / total
        ) * 100.0

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {epoch_loss:.6f} | "
            f"Accuracy: {epoch_accuracy:.2f}%"
        )

    # --------------------------------------------------------
    # SAVE CHECKPOINT
    # --------------------------------------------------------

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "version": "V7.6b",
            "training_pairs": len(
                training_records
            ),
            "same_pairs": training_same,
            "different_pairs": training_different,
            "base_pairs": len(
                base_records
            ),
            "reversed_same_pairs": reversed_same,
            "reversed_different_pairs": 0,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
        },
        OUTPUT_CHECKPOINT_FILE,
    )

    # --------------------------------------------------------
    # SAVE VOCABULARY
    # --------------------------------------------------------

    vocabulary_copy = dict(vocabulary)

    vocabulary_copy[
        "version"
    ] = "V7.6b"

    with open(
        OUTPUT_VOCABULARY_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            vocabulary_copy,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # COMPLETE
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("V7.6b TRAINING COMPLETE")
    print("=" * 72)

    print()
    print(
        f"Checkpoint saved: "
        f"{OUTPUT_CHECKPOINT_FILE.name}"
    )

    print(
        f"Vocabulary saved: "
        f"{OUTPUT_VOCABULARY_FILE.name}"
    )

    print()
    print(
        f"Base pairs: "
        f"{len(base_records)}"
    )

    print(
        f"Training pairs: "
        f"{len(training_records)}"
    )

    print(
        f"SAME: "
        f"{training_same}"
    )

    print(
        f"DIFFERENT: "
        f"{training_different}"
    )

    print(
        f"Reversed SAME added: "
        f"{reversed_same}"
    )

    print(
        f"Reversed DIFFERENT added: "
        f"0"
    )

    print()
    print(
        "V7.5 checkpoint preserved: YES"
    )

    print(
        "V7.6 checkpoint preserved: YES"
    )

    print(
        "Protected benchmark modified: NO"
    )


if __name__ == "__main__":
    main()