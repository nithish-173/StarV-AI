import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ============================================================
# PATH SETUP
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from ai_core.semantic_pair_transformer_v7 import (
    SemanticPairTransformerV7
)

from learning.dataset.semantic_pair_tokenizer_v7 import (
    SemanticPairTokenizerV7
)


DATASET_DIR = ROOT / "learning" / "dataset"
AI_CORE_DIR = ROOT / "ai_core"


# ============================================================
# DATASETS
# ============================================================

TRAINING_FILES = [
    DATASET_DIR / "semantic_pairs.jsonl",
    DATASET_DIR / "paraphrase_pairs.jsonl",
    DATASET_DIR / "semantic_targeted_v3_pairs.jsonl",
    DATASET_DIR / "semantic_positive_augmentation_v7_1.jsonl",
]


# ============================================================
# V7 BASE VOCABULARY
# ============================================================
#
# This is the existing V2 rebuilt vocabulary used by V7.
#
# V7 tokenizer loads this vocabulary and adds <SEP>.
# Therefore:
#
#   Base vocabulary = 153
#   <SEP>           = 153
#   Final V7 vocab  = 154
#
# ============================================================

BASE_VOCABULARY_FILE = (
    AI_CORE_DIR /
    "semantic_vocabulary_rebuilt.json"
)


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_MODEL = (
    AI_CORE_DIR /
    "semantic_pair_transformer_v7_1.pt"
)

OUTPUT_VOCAB = (
    AI_CORE_DIR /
    "semantic_pair_transformer_v7_1_vocabulary.json"
)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 256
DROPOUT = 0.1

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.0003

RANDOM_SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(RANDOM_SEED)


# ============================================================
# JSONL LOADER
# ============================================================

def load_jsonl(file_path):

    records = []

    if not file_path.exists():

        raise FileNotFoundError(
            f"Training dataset not found:\n"
            f"{file_path}"
        )

    with file_path.open(
        "r",
        encoding="utf-8"
    ) as f:

        for line_number, line in enumerate(
            f,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            try:

                record = json.loads(line)

            except json.JSONDecodeError as exc:

                raise ValueError(
                    f"Invalid JSON in "
                    f"{file_path.name}:"
                    f"{line_number}\n"
                    f"{exc}"
                ) from exc

            records.append(record)

    return records


# ============================================================
# LOAD ALL TRAINING DATA
# ============================================================

def load_training_records():

    all_records = []

    print("=" * 70)
    print("V7.1 TRAINING DATA")
    print("=" * 70)

    for file_path in TRAINING_FILES:

        records = load_jsonl(
            file_path
        )

        print(
            f"{file_path.name:<50}"
            f"{len(records):>5} records"
        )

        all_records.extend(records)

    print("-" * 70)

    print(
        f"Total training records : "
        f"{len(all_records)}"
    )

    same_count = sum(
        record["label"] == 1
        for record in all_records
    )

    different_count = sum(
        record["label"] == 0
        for record in all_records
    )

    print(
        f"SAME records           : "
        f"{same_count}"
    )

    print(
        f"DIFFERENT records      : "
        f"{different_count}"
    )

    return all_records


# ============================================================
# TOKENIZER
# ============================================================

def load_tokenizer():

    print()
    print("=" * 70)
    print("LOADING V7 TOKENIZER")
    print("=" * 70)

    if not BASE_VOCABULARY_FILE.exists():

        raise FileNotFoundError(
            "V7 base vocabulary not found:\n"
            f"{BASE_VOCABULARY_FILE}"
        )

    print(
        "Base vocabulary file:"
    )

    print(
        BASE_VOCABULARY_FILE
    )

    tokenizer = (
        SemanticPairTokenizerV7
        .build_from_vocabulary_file(
            BASE_VOCABULARY_FILE
        )
    )

    tokenizer.validate()

    vocabulary_size = (
        len(tokenizer.token_to_id)
    )

    print(
        f"Vocabulary size : "
        f"{vocabulary_size}"
    )

    print(
        f"<PAD> ID        : "
        f"{tokenizer.token_to_id['<PAD>']}"
    )

    print(
        f"<UNK> ID        : "
        f"{tokenizer.token_to_id['<UNK>']}"
    )

    print(
        f"<BOS> ID        : "
        f"{tokenizer.token_to_id['<BOS>']}"
    )

    print(
        f"<EOS> ID        : "
        f"{tokenizer.token_to_id['<EOS>']}"
    )

    print(
        f"<SEP> ID        : "
        f"{tokenizer.token_to_id['<SEP>']}"
    )

    if vocabulary_size != 154:

        raise ValueError(
            "Unexpected V7 vocabulary size. "
            f"Expected 154, got {vocabulary_size}."
        )

    return tokenizer


# ============================================================
# DATASET CLASS
# ============================================================

class SemanticPairDataset(Dataset):

    def __init__(
        self,
        records,
        tokenizer
    ):

        self.records = records
        self.tokenizer = tokenizer

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        encoded = (
            self.tokenizer.encode_pair(
                record["sentence_a"],
                record["sentence_b"],
                max_length=MAX_SEQUENCE_LENGTH,
            )
        )

        return {
            "input_ids": torch.tensor(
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
# MODEL
# ============================================================

def create_model(
    vocab_size
):

    model = (
        SemanticPairTransformerV7(
            vocab_size=vocab_size,
            embedding_dim=EMBEDDING_DIM,
            num_heads=NUM_HEADS,
            num_layers=NUM_LAYERS,
            feedforward_dim=FEEDFORWARD_DIM,
            max_sequence_length=MAX_SEQUENCE_LENGTH,
            dropout=DROPOUT,
            num_segments=2,
        )
    )

    return model


# ============================================================
# TRAINING
# ============================================================

def train():

    device = torch.device("cpu")

    print()
    print("=" * 70)
    print("V7.1 TRAINING")
    print("=" * 70)

    print(
        f"Device : {device}"
    )

    # --------------------------------------------------------
    # Load training data
    # --------------------------------------------------------

    records = load_training_records()

    # --------------------------------------------------------
    # Load V7 tokenizer
    # --------------------------------------------------------

    tokenizer = load_tokenizer()

    vocabulary_size = (
        len(tokenizer.token_to_id)
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = (
        SemanticPairDataset(
            records,
            tokenizer
        )
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = create_model(
        vocabulary_size
    ).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print()
    print(
        f"Model parameters : "
        f"{parameter_count:,}"
    )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = (
        nn.BCEWithLogitsLoss()
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    print()
    print("-" * 70)

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for batch in loader:

            input_ids = (
                batch["input_ids"]
                .to(device)
            )

            segment_ids = (
                batch["segment_ids"]
                .to(device)
            )

            attention_mask = (
                batch["attention_mask"]
                .to(device)
            )

            labels = (
                batch["label"]
                .to(device)
            )

            optimizer.zero_grad()

            logits = model(
                input_ids=input_ids,
                segment_ids=segment_ids,
                attention_mask=attention_mask,
            )

            logits = logits.squeeze(-1)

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

            probabilities = (
                torch.sigmoid(logits)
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
            f"Epoch {epoch:02d}/{EPOCHS} - "
            f"Loss: {epoch_loss:.6f} - "
            f"Accuracy: {epoch_accuracy:.2f}%"
        )

    # ========================================================
    # SAVE MODEL
    # ========================================================

    AI_CORE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        model.state_dict(),
        OUTPUT_MODEL,
    )

    # --------------------------------------------------------
    # Save model-specific vocabulary
    # --------------------------------------------------------

    vocabulary_data = {
        "version": "7.1",
        "architecture": (
            "SemanticPairTransformerV7"
        ),
        "vocab_size": vocabulary_size,

        "special_tokens": {
            "<PAD>":
                tokenizer.token_to_id.get(
                    "<PAD>"
                ),

            "<UNK>":
                tokenizer.token_to_id.get(
                    "<UNK>"
                ),

            "<BOS>":
                tokenizer.token_to_id.get(
                    "<BOS>"
                ),

            "<EOS>":
                tokenizer.token_to_id.get(
                    "<EOS>"
                ),

            "<SEP>":
                tokenizer.token_to_id.get(
                    "<SEP>"
                ),
        },

        "vocabulary":
            tokenizer.token_to_id,
    }

    with OUTPUT_VOCAB.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            vocabulary_data,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ========================================================
    # FINAL INFORMATION
    # ========================================================

    print()
    print("=" * 70)
    print("V7.1 TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"Training records : "
        f"{len(records)}"
    )

    print(
        f"Vocabulary size  : "
        f"{vocabulary_size}"
    )

    print(
        f"Model parameters : "
        f"{parameter_count:,}"
    )

    print()
    print("Model saved:")
    print(OUTPUT_MODEL)

    print()
    print("Vocabulary saved:")
    print(OUTPUT_VOCAB)

    print()
    print(
        "Protected evaluation datasets "
        "were NOT used:"
    )

    print(
        "  - unseen_paraphrase_pairs.jsonl"
    )

    print(
        "  - semantic_robustness_v7.jsonl"
    )

    print()
    print(
        "V7 original model was NOT modified."
    )


if __name__ == "__main__":
    train()