import json
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------
# Project root
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

# IMPORTANT:
# V7.5 uses the exact 154-token vocabulary mapping used by
# the V7.4 checkpoint.
VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_4_vocabulary.json"
)

V7_TRAINING_FILES = [
    PROJECT_ROOT / "learning" / "dataset" / "semantic_pairs.jsonl",
    PROJECT_ROOT / "learning" / "dataset" / "paraphrase_pairs.jsonl",
    PROJECT_ROOT / "learning" / "dataset" / "semantic_targeted_v3_pairs.jsonl",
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
]

V7_5_RELATION_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_relation_equivalence_v7_5.jsonl"
)

CHECKPOINT_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_5.pt"
)

VOCABULARY_OUTPUT_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_5_vocabulary.json"
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

SEED = 42

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 256
DROPOUT = 0.1

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.0003

DEVICE = torch.device("cpu")


# ---------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------

random.seed(SEED)
torch.manual_seed(SEED)


# ---------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------

class V75Tokenizer:
    """
    Tokenizer using the exact V7.4 154-token vocabulary mapping.

    Special tokens:
        <PAD> = 0
        <UNK> = 1
        <BOS> = 2
        <EOS> = 3
        <SEP> = 153
    """

    def __init__(self, vocabulary_file):

        with open(
            vocabulary_file,
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

        if "token_to_id" not in data:
            raise ValueError(
                "Vocabulary file does not contain token_to_id."
            )

        self.token_to_id = data["token_to_id"]

        self.pad_id = self.token_to_id["<PAD>"]
        self.unk_id = self.token_to_id["<UNK>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]
        self.sep_id = self.token_to_id["<SEP>"]

        self.vocab_size = len(self.token_to_id)

        expected_vocab_size = data.get(
            "vocabulary_size",
            self.vocab_size,
        )

        if self.vocab_size != expected_vocab_size:
            raise ValueError(
                f"Vocabulary mismatch: "
                f"mapping={self.vocab_size}, "
                f"declared={expected_vocab_size}"
            )

        if self.vocab_size != 154:
            raise ValueError(
                f"Expected V7.4 vocabulary size 154, "
                f"got {self.vocab_size}"
            )

        if self.sep_id != 153:
            raise ValueError(
                f"Expected <SEP> ID 153, "
                f"got {self.sep_id}"
            )

    def tokenize(self, text):

        return text.lower().strip().split()

    def encode_pair(self, text_a, text_b):

        tokens_a = self.tokenize(text_a)
        tokens_b = self.tokenize(text_b)

        tokens = (
            ["<BOS>"]
            + tokens_a
            + ["<SEP>"]
            + tokens_b
            + ["<EOS>"]
        )

        segment_ids = (
            [0]
            + [0] * len(tokens_a)
            + [0]
            + [1] * len(tokens_b)
            + [1]
        )

        token_ids = [
            self.token_to_id.get(
                token,
                self.unk_id,
            )
            for token in tokens
        ]

        token_ids = token_ids[
            :MAX_SEQUENCE_LENGTH
        ]

        segment_ids = segment_ids[
            :MAX_SEQUENCE_LENGTH
        ]

        attention_mask = [
            1
        ] * len(token_ids)

        padding_length = (
            MAX_SEQUENCE_LENGTH
            - len(token_ids)
        )

        if padding_length > 0:

            token_ids += [
                self.pad_id
            ] * padding_length

            segment_ids += [
                0
            ] * padding_length

            attention_mask += [
                0
            ] * padding_length

        return {
            "token_ids": token_ids,
            "segment_ids": segment_ids,
            "attention_mask": attention_mask,
        }


# ---------------------------------------------------------
# Label normalization
# ---------------------------------------------------------

def normalize_label(value):

    if isinstance(value, str):

        value = value.strip().upper()

        if value == "SAME":
            return 1

        if value == "DIFFERENT":
            return 0

        raise ValueError(
            f"Unknown label: {value}"
        )

    return int(value)


# ---------------------------------------------------------
# JSONL loader
# ---------------------------------------------------------

def read_jsonl(path):

    records = []

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        for line_number, line in enumerate(
            f,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            record = json.loads(line)

            if (
                "sentence_a" in record
                and "sentence_b" in record
            ):

                text_a = record["sentence_a"]
                text_b = record["sentence_b"]

            elif (
                "text_a" in record
                and "text_b" in record
            ):

                text_a = record["text_a"]
                text_b = record["text_b"]

            else:

                raise ValueError(
                    f"Missing sentence/text fields "
                    f"in {path.name} "
                    f"line {line_number}"
                )

            if "label" not in record:

                raise ValueError(
                    f"Missing label in "
                    f"{path.name} "
                    f"line {line_number}"
                )

            label = normalize_label(
                record["label"]
            )

            records.append(
                {
                    "text_a": text_a,
                    "text_b": text_b,
                    "label": label,
                }
            )

    return records


# ---------------------------------------------------------
# Load combined V7.5 training data
# ---------------------------------------------------------

def load_training_data():

    records = []

    print("\nLoading base training data...")

    for path in V7_TRAINING_FILES:

        if not path.exists():

            raise FileNotFoundError(
                f"Training file not found:\n{path}"
            )

        data = read_jsonl(path)

        records.extend(data)

        print(
            f"  {path.name}: "
            f"{len(data)} records"
        )

    print(
        "\nLoading V7.5 "
        "relation-equivalence data..."
    )

    if not V7_5_RELATION_FILE.exists():

        raise FileNotFoundError(
            f"V7.5 dataset not found:\n"
            f"{V7_5_RELATION_FILE}"
        )

    relation_data = read_jsonl(
        V7_5_RELATION_FILE
    )

    print(
        f"  {V7_5_RELATION_FILE.name}: "
        f"{len(relation_data)} records"
    )

    records.extend(relation_data)

    return records


# ---------------------------------------------------------
# Dataset
# ---------------------------------------------------------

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
            record["text_a"],
            record["text_b"],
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


# ---------------------------------------------------------
# Main training
# ---------------------------------------------------------

def main():

    print("=" * 70)
    print(
        "Semantic Pair Transformer V7.5 Training"
    )
    print("=" * 70)

    print(
        f"\nDevice: {DEVICE}"
    )

    print(
        f"Seed: {SEED}"
    )

    # -----------------------------------------------------
    # Vocabulary
    # -----------------------------------------------------

    tokenizer = V75Tokenizer(
        VOCABULARY_FILE
    )

    print(
        f"\nVocabulary size: "
        f"{tokenizer.vocab_size}"
    )

    print(
        f"<PAD>: {tokenizer.pad_id}"
    )

    print(
        f"<UNK>: {tokenizer.unk_id}"
    )

    print(
        f"<BOS>: {tokenizer.bos_id}"
    )

    print(
        f"<EOS>: {tokenizer.eos_id}"
    )

    print(
        f"<SEP>: {tokenizer.sep_id}"
    )

    # -----------------------------------------------------
    # Data
    # -----------------------------------------------------

    records = load_training_data()

    random.Random(SEED).shuffle(
        records
    )

    same_count = sum(
        1
        for record in records
        if record["label"] == 1
    )

    different_count = sum(
        1
        for record in records
        if record["label"] == 0
    )

    print(
        "\nCombined training dataset:"
    )

    print(
        f"  Total: {len(records)}"
    )

    print(
        f"  SAME: {same_count}"
    )

    print(
        f"  DIFFERENT: {different_count}"
    )

    dataset = SemanticPairDataset(
        records,
        tokenizer,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    # -----------------------------------------------------
    # Model
    # -----------------------------------------------------

    model = SemanticPairTransformerV7(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
    ).to(DEVICE)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"\nModel parameters: "
        f"{parameter_count:,}"
    )

    # -----------------------------------------------------
    # Loss
    # -----------------------------------------------------

    criterion = nn.BCEWithLogitsLoss()

    # -----------------------------------------------------
    # Optimizer
    # -----------------------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # -----------------------------------------------------
    # Training
    # -----------------------------------------------------

    print(
        "\nStarting training..."
    )

    print(
        "-" * 70
    )

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for batch in loader:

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
                "label"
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
        ) * 100

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {epoch_loss:.6f} | "
            f"Accuracy: "
            f"{epoch_accuracy:.2f}%"
        )

    # -----------------------------------------------------
    # Save checkpoint
    # -----------------------------------------------------

    torch.save(
        model.state_dict(),
        CHECKPOINT_FILE,
    )

    # -----------------------------------------------------
    # Save vocabulary
    # -----------------------------------------------------

    vocabulary_output = {
        "version": "7.5",
        "vocabulary_size": (
            tokenizer.vocab_size
        ),
        "token_to_id": (
            tokenizer.token_to_id
        ),
        "id_to_token": {
            str(index): token
            for token, index
            in tokenizer.token_to_id.items()
        },
    }

    with open(
        VOCABULARY_OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            vocabulary_output,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # -----------------------------------------------------
    # Completion
    # -----------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "V7.5 TRAINING COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        "\nCheckpoint saved:"
    )

    print(
        CHECKPOINT_FILE
    )

    print(
        "\nVocabulary saved:"
    )

    print(
        VOCABULARY_OUTPUT_FILE
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "V7.4 checkpoint was NOT modified."
    )

    print(
        "Protected benchmarks were NOT used."
    )

    print(
        "V7.5 relation-equivalence data "
        "was added to training."
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()