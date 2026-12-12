import sys
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# PROJECT ROOT / PYTHON PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7
from learning.dataset.semantic_pair_tokenizer_v7 import SemanticPairTokenizerV7


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# PATHS
# ============================================================

BASE_VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_vocabulary_rebuilt.json"
)

OUTPUT_MODEL_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_2.pt"
)

OUTPUT_VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_2_vocabulary.json"
)


# Existing V7.1 training datasets
TRAINING_FILES = [
    (
        PROJECT_ROOT
        / "learning"
        / "dataset"
        / "semantic_pairs.jsonl"
    ),

    (
        PROJECT_ROOT
        / "learning"
        / "dataset"
        / "paraphrase_pairs.jsonl"
    ),

    (
        PROJECT_ROOT
        / "learning"
        / "dataset"
        / "semantic_targeted_v3_pairs.jsonl"
    ),

    (
        PROJECT_ROOT
        / "learning"
        / "dataset"
        / "semantic_positive_augmentation_v7_1.jsonl"
    ),

    (
        PROJECT_ROOT
        / "learning"
        / "dataset"
        / "semantic_targeted_v7_2_pairs.jsonl"
    ),
]


# Protected evaluation datasets.
# These MUST NOT be used for training.
PROTECTED_FILES = [
    (
        PROJECT_ROOT
        / "learning"
        / "dataset"
        / "unseen_paraphrase_pairs.jsonl"
    ),

    (
        PROJECT_ROOT
        / "learning"
        / "dataset"
        / "semantic_robustness_v7.jsonl"
    ),
]


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.0003

MAX_SEQUENCE_LENGTH = 256

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
DROPOUT = 0.1
NUM_SEGMENTS = 2


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cpu")


# ============================================================
# DATA LOADING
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


# ============================================================
# DATASET
# ============================================================

class SemanticPairDataset(Dataset):

    def __init__(
        self,
        records,
        tokenizer,
        max_length,
    ):

        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length


    def __len__(self):

        return len(self.records)


    def __getitem__(self, index):

        record = self.records[index]

        if "text_a" in record:
            text_a = record["text_a"]
        else:
            text_a = record["sentence_a"]


        if "text_b" in record:
            text_b = record["text_b"]
        else:
            text_b = record["sentence_b"]


        label = record["label"]

        if isinstance(label, str):

            label = label.upper()

            if label == "SAME":
                label = 1.0

            elif label == "DIFFERENT":
                label = 0.0

            else:
                raise ValueError(
                    f"Unknown label: {label}"
                )

        else:

            label = float(label)


        encoded = self.tokenizer.encode_pair(
            text_a,
            text_b,
            max_length=self.max_length,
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
                label,
                dtype=torch.float32,
            ),
        }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("V7.2 SEMANTIC PAIR TRANSFORMER TRAINING")
    print("=" * 70)

    print(f"Device : {DEVICE}")
    print(f"Seed   : {SEED}")


    # --------------------------------------------------------
    # Verify protected datasets are NOT included
    # --------------------------------------------------------

    training_paths = {
        path.resolve()
        for path in TRAINING_FILES
    }

    protected_paths = {
        path.resolve()
        for path in PROTECTED_FILES
    }

    accidental_overlap = (
        training_paths & protected_paths
    )

    if accidental_overlap:

        raise RuntimeError(
            "Protected evaluation dataset was included "
            "in training files."
        )


    # --------------------------------------------------------
    # Load training records
    # --------------------------------------------------------

    all_records = []

    dataset_counts = []

    for path in TRAINING_FILES:

        if not path.exists():

            raise FileNotFoundError(
                f"Training dataset not found: {path}"
            )

        records = load_jsonl(path)

        all_records.extend(records)

        dataset_counts.append(
            (
                path.name,
                len(records),
            )
        )


    # --------------------------------------------------------
    # Dataset statistics
    # --------------------------------------------------------

    same_count = 0
    different_count = 0

    for record in all_records:

        label = record["label"]

        if isinstance(label, str):
            label = label.upper()

        if label == "SAME" or label == 1:
            same_count += 1

        elif label == "DIFFERENT" or label == 0:
            different_count += 1

        else:

            raise ValueError(
                f"Invalid label in training data: {label}"
            )


    print()
    print("-" * 70)
    print("TRAINING DATASETS")
    print("-" * 70)

    for name, count in dataset_counts:

        print(
            f"{name:<45} : {count}"
        )

    print("-" * 70)

    print(
        f"Total training records : "
        f"{len(all_records)}"
    )

    print(
        f"SAME                   : "
        f"{same_count}"
    )

    print(
        f"DIFFERENT              : "
        f"{different_count}"
    )


    # --------------------------------------------------------
    # Expected dataset size
    # --------------------------------------------------------

    expected_total = 260

    if len(all_records) != expected_total:

        raise RuntimeError(
            f"Expected {expected_total} training records, "
            f"but found {len(all_records)}."
        )


    # --------------------------------------------------------
    # Build tokenizer
    # --------------------------------------------------------

    tokenizer = (
        SemanticPairTokenizerV7
        .build_from_vocabulary_file(
            BASE_VOCABULARY_FILE
        )
    )


    # --------------------------------------------------------
    # Save V7.2 vocabulary
    # --------------------------------------------------------

    vocabulary_data = None

    with open(
        BASE_VOCABULARY_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        vocabulary_data = json.load(file)


    # --------------------------------------------------------
    # Add <SEP> if required
    # --------------------------------------------------------

    if isinstance(vocabulary_data, dict):

        if "vocabulary" in vocabulary_data:

            vocabulary = dict(
                vocabulary_data["vocabulary"]
            )

            if "<SEP>" not in vocabulary:

                next_id = max(
                    vocabulary.values()
                ) + 1

                vocabulary["<SEP>"] = next_id

            final_vocabulary_data = vocabulary_data.copy()
            final_vocabulary_data["vocabulary"] = vocabulary

        elif "token_to_id" in vocabulary_data:

            token_to_id = dict(
                vocabulary_data["token_to_id"]
            )

            if "<SEP>" not in token_to_id:

                next_id = max(
                    token_to_id.values()
                ) + 1

                token_to_id["<SEP>"] = next_id

            final_vocabulary_data = (
                vocabulary_data.copy()
            )

            final_vocabulary_data[
                "token_to_id"
            ] = token_to_id

        else:

            final_vocabulary_data = vocabulary_data.copy()

    else:

        final_vocabulary_data = vocabulary_data


    # --------------------------------------------------------
    # Save vocabulary
    # --------------------------------------------------------

    with open(
        OUTPUT_VOCABULARY_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            final_vocabulary_data,
            file,
            indent=2,
            ensure_ascii=False,
        )


    # --------------------------------------------------------
    # Rebuild tokenizer from saved V7.2 vocabulary
    # --------------------------------------------------------

    tokenizer = (
        SemanticPairTokenizerV7
        .build_from_vocabulary_file(
            OUTPUT_VOCABULARY_FILE
        )
    )


    # --------------------------------------------------------
    # Determine final vocabulary size
    # --------------------------------------------------------

    with open(
        OUTPUT_VOCABULARY_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        saved_vocab = json.load(file)


    if isinstance(saved_vocab, dict):

        if "vocabulary" in saved_vocab:

            vocab_size = len(
                saved_vocab["vocabulary"]
            )

        elif "token_to_id" in saved_vocab:

            vocab_size = len(
                saved_vocab["token_to_id"]
            )

        else:

            vocab_size = len(saved_vocab)

    else:

        vocab_size = len(saved_vocab)


    print()
    print(
        f"Vocabulary size : {vocab_size}"
    )


    # --------------------------------------------------------
    # Create dataset
    # --------------------------------------------------------

    dataset = SemanticPairDataset(
        records=all_records,
        tokenizer=tokenizer,
        max_length=MAX_SEQUENCE_LENGTH,
    )


    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    generator = torch.Generator()

    generator.manual_seed(SEED)

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )


    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = SemanticPairTransformerV7(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
        num_segments=NUM_SEGMENTS,
    )


    model.to(DEVICE)


    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = nn.BCEWithLogitsLoss()


    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )


    # --------------------------------------------------------
    # Model information
    # --------------------------------------------------------

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )


    print(
        f"Model parameters : "
        f"{parameter_count:,}"
    )

    print(
        f"Batch size       : "
        f"{BATCH_SIZE}"
    )

    print(
        f"Epochs           : "
        f"{EPOCHS}"
    )

    print(
        f"Learning rate    : "
        f"{LEARNING_RATE}"
    )


    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print()
    print("-" * 70)
    print("TRAINING")
    print("-" * 70)


    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        correct = 0
        total = 0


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
                "label"
            ].to(DEVICE)


            optimizer.zero_grad()


            logits = model(
                token_ids=token_ids,
                segment_ids=segment_ids,
                attention_mask=attention_mask,
            )


            logits = logits.view(-1)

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
            f"Epoch {epoch + 1:02d}/{EPOCHS} "
            f"- Loss: {epoch_loss:.6f} "
            f"- Acc: {epoch_accuracy:.2f}%"
        )


    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    torch.save(
        model.state_dict(),
        OUTPUT_MODEL_FILE,
    )


    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("V7.2 TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"Training records : "
        f"{len(all_records)}"
    )

    print(
        f"SAME             : "
        f"{same_count}"
    )

    print(
        f"DIFFERENT        : "
        f"{different_count}"
    )

    print(
        f"Vocabulary       : "
        f"{vocab_size}"
    )

    print(
        f"Parameters       : "
        f"{parameter_count:,}"
    )

    print(
        f"Model saved      : "
        f"{OUTPUT_MODEL_FILE}"
    )

    print(
        f"Vocabulary saved : "
        f"{OUTPUT_VOCABULARY_FILE}"
    )

    print()
    print(
        "Protected evaluation datasets were NOT used:"
    )

    for path in PROTECTED_FILES:

        print(
            f"- {path.name}"
        )

    print()
    print(
        "V7 original model was NOT modified."
    )

    print(
        "V7.1 model was NOT modified."
    )

    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()