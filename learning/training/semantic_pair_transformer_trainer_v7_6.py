import json
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ============================================================
# PROJECT ROOT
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
# FILES
# ============================================================

BASE_FILES = [
    PROJECT_ROOT / "learning" / "dataset" / "semantic_pairs.jsonl",
    PROJECT_ROOT / "learning" / "dataset" / "paraphrase_pairs.jsonl",
    PROJECT_ROOT / "learning" / "dataset" / "semantic_targeted_v3_pairs.jsonl",
    PROJECT_ROOT / "learning" / "dataset" / "semantic_positive_augmentation_v7_1.jsonl",
    PROJECT_ROOT / "learning" / "dataset" / "semantic_targeted_v7_2_pairs.jsonl",
    PROJECT_ROOT / "learning" / "dataset" / "semantic_entity_generalization_v7_4.jsonl",
    PROJECT_ROOT / "learning" / "dataset" / "semantic_relation_equivalence_v7_5.jsonl",
]

CHECKPOINT_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_6.pt"
)

VOCABULARY_SOURCE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_5_vocabulary.json"
)

VOCABULARY_OUTPUT = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_6_vocabulary.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.0003
MAX_SEQUENCE_LENGTH = 256

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
DROPOUT = 0.1

DEVICE = torch.device("cpu")


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# DATASET LOADING
# ============================================================

def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            records.append(json.loads(line))

    return records


def normalize_label(value):
    if isinstance(value, int):
        return value

    if isinstance(value, float):
        return int(value)

    if isinstance(value, str):
        value = value.strip().upper()

        if value == "SAME":
            return 1

        if value == "DIFFERENT":
            return 0

    raise ValueError(f"Unsupported label: {value}")


def load_base_dataset():
    all_records = []

    for path in BASE_FILES:
        records = load_jsonl(path)

        all_records.extend(records)

        print(
            f"Loaded {len(records):3d} pairs from "
            f"{path.name}"
        )

    normalized = []

    for record in all_records:

        # ----------------------------------------------------
        # Older datasets use:
        # text_a / text_b
        # ----------------------------------------------------

        if "text_a" in record and "text_b" in record:
            sentence_a = record["text_a"]
            sentence_b = record["text_b"]

        # ----------------------------------------------------
        # Newer datasets use:
        # sentence_a / sentence_b
        # ----------------------------------------------------

        elif "sentence_a" in record and "sentence_b" in record:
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
                "label": normalize_label(record["label"]),
            }
        )

    return normalized


# ============================================================
# SYMMETRY AUGMENTATION
# ============================================================

def create_symmetric_dataset(records):
    augmented = []

    for record in records:

        original = {
            "sentence_a": record["sentence_a"],
            "sentence_b": record["sentence_b"],
            "label": record["label"],
        }

        reversed_pair = {
            "sentence_a": record["sentence_b"],
            "sentence_b": record["sentence_a"],
            "label": record["label"],
        }

        augmented.append(original)
        augmented.append(reversed_pair)

    return augmented


# ============================================================
# DATASET
# ============================================================

class SemanticPairDataset(Dataset):

    def __init__(self, records, tokenizer):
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
                record["label"],
                dtype=torch.float32,
            ),
        )


# ============================================================
# VOCABULARY
# ============================================================

def load_vocabulary():

    with open(
        VOCABULARY_SOURCE,
        "r",
        encoding="utf-8",
    ) as file:
        vocabulary = json.load(file)

    # Preserve exact V7.5 vocabulary mapping.
    with open(
        VOCABULARY_OUTPUT,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            vocabulary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    return vocabulary


def build_tokenizer(vocabulary):

    tokenizer = SemanticPairTokenizerV7()

    tokenizer.token_to_id = vocabulary["token_to_id"]

    tokenizer.id_to_token = {
        int(token_id): token
        for token, token_id
        in vocabulary["token_to_id"].items()
    }

    return tokenizer


# ============================================================
# MODEL
# ============================================================

def build_model(vocab_size):

    model = SemanticPairTransformerV7(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
    )

    return model.to(DEVICE)


# ============================================================
# TRAINING
# ============================================================

def train():

    print("=" * 72)
    print("V7.6 SYMMETRY INTERVENTION TRAINING")
    print("=" * 72)

    print(f"Device: {DEVICE}")
    print(f"Seed: {SEED}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print()

    # --------------------------------------------------------
    # Load base data
    # --------------------------------------------------------

    base_records = load_base_dataset()

    base_same = sum(
        record["label"] == 1
        for record in base_records
    )

    base_different = sum(
        record["label"] == 0
        for record in base_records
    )

    print()

    print(
        f"Base dataset: {len(base_records)} "
        f"(SAME={base_same}, DIFFERENT={base_different})"
    )

    # --------------------------------------------------------
    # Create reversed pairs
    # --------------------------------------------------------

    training_records = create_symmetric_dataset(
        base_records
    )

    same_count = sum(
        record["label"] == 1
        for record in training_records
    )

    different_count = sum(
        record["label"] == 0
        for record in training_records
    )

    print(
        f"Symmetric dataset: {len(training_records)} "
        f"(SAME={same_count}, DIFFERENT={different_count})"
    )

    print(
        f"Symmetry multiplier: "
        f"{len(training_records) / len(base_records):.2f}x"
    )

    # --------------------------------------------------------
    # Vocabulary
    # --------------------------------------------------------

    vocabulary = load_vocabulary()

    tokenizer = build_tokenizer(vocabulary)

    vocab_size = len(
        vocabulary["token_to_id"]
    )

    print(
        f"Vocabulary size: {vocab_size}"
    )

    # --------------------------------------------------------
    # Dataset / DataLoader
    # --------------------------------------------------------

    dataset = SemanticPairDataset(
        training_records,
        tokenizer,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = build_model(vocab_size)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"Model parameters: {parameter_count:,}"
    )

    # --------------------------------------------------------
    # Loss / Optimizer
    # --------------------------------------------------------

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print()
    print("-" * 72)
    print("TRAINING")
    print("-" * 72)

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0
        total_correct = 0
        total_examples = 0

        for (
            token_ids,
            segment_ids,
            attention_mask,
            labels,
        ) in loader:

            token_ids = token_ids.to(DEVICE)
            segment_ids = segment_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            labels = labels.to(DEVICE)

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
                torch.sigmoid(logits) >= 0.5
            ).float()

            total_correct += (
                predictions == labels
            ).sum().item()

            total_examples += labels.size(0)

        epoch_loss = (
            total_loss / total_examples
        )

        epoch_accuracy = (
            total_correct
            / total_examples
            * 100.0
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {epoch_loss:.6f} | "
            f"Accuracy: {epoch_accuracy:.2f}%"
        )

    # --------------------------------------------------------
    # Save checkpoint
    # --------------------------------------------------------

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "embedding_dim": EMBEDDING_DIM,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "feedforward_dim": FEEDFORWARD_DIM,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "dropout": DROPOUT,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "training_pairs": len(training_records),
        "base_pairs": len(base_records),
        "symmetry_augmentation": True,
    }

    torch.save(
        checkpoint,
        CHECKPOINT_FILE,
    )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print()

    print("=" * 72)
    print("V7.6 TRAINING COMPLETE")
    print("=" * 72)

    print(
        f"Checkpoint saved: "
        f"{CHECKPOINT_FILE.name}"
    )

    print(
        f"Vocabulary saved: "
        f"{VOCABULARY_OUTPUT.name}"
    )

    print(
        f"Training pairs: "
        f"{len(training_records)}"
    )

    print(
        f"SAME: {same_count}"
    )

    print(
        f"DIFFERENT: {different_count}"
    )

    print()

    print("V7.5 checkpoint preserved: YES")
    print("Protected benchmark modified: NO")

    print("=" * 72)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    train()