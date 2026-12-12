import json
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ============================================================================
# PROJECT ROOT
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7


# ============================================================================
# PATHS
# ============================================================================

DATASET_DIR = PROJECT_ROOT / "learning" / "dataset"
AI_CORE_DIR = PROJECT_ROOT / "ai_core"

BASE_FILES = [
    DATASET_DIR / "semantic_pairs.jsonl",
    DATASET_DIR / "paraphrase_pairs.jsonl",
    DATASET_DIR / "semantic_targeted_v3_pairs.jsonl",
    DATASET_DIR / "semantic_positive_augmentation_v7_1.jsonl",
    DATASET_DIR / "semantic_targeted_v7_2_pairs.jsonl",
    DATASET_DIR / "semantic_entity_generalization_v7_4.jsonl",
    DATASET_DIR / "semantic_relation_equivalence_v7_5.jsonl",
]

# Existing controlled hard-negative source.
HARD_NEGATIVE_FILE = (
    DATASET_DIR / "semantic_hard_negative_v5_pairs.jsonl"
)

# V7.5 vocabulary is the stable vocabulary used by the accepted model.
BASE_VOCABULARY_FILE = (
    AI_CORE_DIR / "semantic_pair_transformer_v7_5_vocabulary.json"
)

OUTPUT_CHECKPOINT = (
    AI_CORE_DIR / "semantic_pair_transformer_v7_7.pt"
)

OUTPUT_VOCABULARY = (
    AI_CORE_DIR / "semantic_pair_transformer_v7_7_vocabulary.json"
)


# ============================================================================
# CONFIGURATION
# ============================================================================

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

DEVICE = torch.device("cpu")


# ============================================================================
# REPRODUCIBILITY
# ============================================================================

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================================
# LABEL NORMALIZATION
# ============================================================================

def normalize_label(label):
    if isinstance(label, str):
        value = label.strip().upper()

        if value == "SAME":
            return 1

        if value == "DIFFERENT":
            return 0

    if isinstance(label, bool):
        return int(label)

    if isinstance(label, int):
        if label in (0, 1):
            return label

    if isinstance(label, float):
        if label in (0.0, 1.0):
            return int(label)

    raise ValueError(
        f"Unsupported label: {label!r}"
    )


# ============================================================================
# TOKENIZER
# ============================================================================

class DirectPairTokenizer:
    """
    Direct tokenizer using the exact V7.5 vocabulary mapping.
    """

    def __init__(self, token_to_id):
        self.token_to_id = token_to_id

        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
        self.sep_token = "<SEP>"

        self.pad_id = self.token_to_id[self.pad_token]
        self.unk_id = self.token_to_id[self.unk_token]
        self.bos_id = self.token_to_id[self.bos_token]
        self.eos_id = self.token_to_id[self.eos_token]
        self.sep_id = self.token_to_id[self.sep_token]

    def tokenize(self, text):
        return text.strip().split()

    def encode_text(self, text):
        tokens = self.tokenize(text)

        ids = [self.bos_id]

        for token in tokens:
            ids.append(
                self.token_to_id.get(
                    token,
                    self.unk_id,
                )
            )

        ids.append(self.eos_id)

        return ids

    def encode_pair(
        self,
        sentence_a,
        sentence_b,
        max_length=MAX_SEQUENCE_LENGTH,
    ):
        ids_a = self.encode_text(sentence_a)
        ids_b = self.encode_text(sentence_b)

        token_ids = (
            ids_a
            + [self.sep_id]
            + ids_b
        )

        segment_ids = (
            [0] * (len(ids_a) + 1)
            + [1] * len(ids_b)
        )

        attention_mask = [1] * len(token_ids)

        if len(token_ids) > max_length:
            token_ids = token_ids[:max_length]
            segment_ids = segment_ids[:max_length]
            attention_mask = attention_mask[:max_length]

        padding_length = max_length - len(token_ids)

        if padding_length > 0:
            token_ids += (
                [self.pad_id] * padding_length
            )

            segment_ids += (
                [0] * padding_length
            )

            attention_mask += (
                [0] * padding_length
            )

        return {
            "token_ids": token_ids,
            "segment_ids": segment_ids,
            "attention_mask": attention_mask,
        }


# ============================================================================
# DATASET
# ============================================================================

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


# ============================================================================
# LOAD JSONL
# ============================================================================

def load_jsonl(path):
    records = []

    with open(
        path,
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

            record = json.loads(line)

            # Older datasets.
            if (
                "text_a" in record
                and "text_b" in record
            ):
                sentence_a = record["text_a"]
                sentence_b = record["text_b"]

            # Newer datasets.
            elif (
                "sentence_a" in record
                and "sentence_b" in record
            ):
                sentence_a = record["sentence_a"]
                sentence_b = record["sentence_b"]

            else:
                raise ValueError(
                    f"Unsupported schema in "
                    f"{path.name}, line {line_number}.\n"
                    f"Available keys: "
                    f"{list(record.keys())}"
                )

            records.append(
                {
                    "sentence_a": sentence_a,
                    "sentence_b": sentence_b,
                    "label": normalize_label(
                        record["label"]
                    ),
                }
            )

    return records


# ============================================================================
# LOAD BASE DATASET
# ============================================================================

def load_base_dataset():
    all_records = []

    for path in BASE_FILES:
        records = load_jsonl(path)

        print(
            f"Loaded {len(records):3d} pairs from "
            f"{path.name}"
        )

        all_records.extend(records)

    return all_records


# ============================================================================
# LOAD HARD NEGATIVES
# ============================================================================

def load_hard_negatives():
    """
    Load existing V5 hard-negative DIFFERENT examples.

    Only DIFFERENT records are accepted here.
    No new semantic labels are invented.
    """

    if not HARD_NEGATIVE_FILE.exists():
        raise FileNotFoundError(
            f"Hard-negative dataset not found:\n"
            f"{HARD_NEGATIVE_FILE}"
        )

    records = load_jsonl(
        HARD_NEGATIVE_FILE
    )

    hard_negatives = [
        record
        for record in records
        if record["label"] == 0
    ]

    return hard_negatives


# ============================================================================
# BALANCED V7.7 INTERVENTION
# ============================================================================

def build_v7_7_dataset(
    base_records,
    hard_negatives,
):
    """
    V7.7 strategy:

    1. Preserve every V7.5 base pair.
    2. Add relation-equivalence SAME examples already present
       in semantic_relation_equivalence_v7_5.jsonl.
    3. Add controlled DIFFERENT hard negatives.
    4. Keep the intervention balanced by adding the same number
       of SAME and DIFFERENT intervention examples.

    The intervention uses existing verified datasets only.
    """

    # ------------------------------------------------------------------------
    # Existing base counts
    # ------------------------------------------------------------------------

    base_same = [
        record
        for record in base_records
        if record["label"] == 1
    ]

    base_different = [
        record
        for record in base_records
        if record["label"] == 0
    ]

    # ------------------------------------------------------------------------
    # SAME intervention
    #
    # Use the existing relation-equivalence V7.5 dataset.
    # It is already part of the base dataset, but we deliberately sample
    # it again as a focused intervention.
    # ------------------------------------------------------------------------

    relation_equivalence_records = load_jsonl(
        DATASET_DIR
        / "semantic_relation_equivalence_v7_5.jsonl"
    )

    same_intervention = [
        record
        for record in relation_equivalence_records
        if record["label"] == 1
    ]

    # ------------------------------------------------------------------------
    # DIFFERENT intervention
    #
    # Existing hard negatives are all DIFFERENT.
    # Select a balanced number equal to SAME intervention count.
    # ------------------------------------------------------------------------

    random.shuffle(hard_negatives)

    intervention_count = min(
        len(same_intervention),
        len(hard_negatives),
    )

    same_intervention = same_intervention[
        :intervention_count
    ]

    different_intervention = hard_negatives[
        :intervention_count
    ]

    # ------------------------------------------------------------------------
    # Final dataset
    # ------------------------------------------------------------------------

    final_records = (
        list(base_records)
        + list(same_intervention)
        + list(different_intervention)
    )

    random.shuffle(final_records)

    return (
        final_records,
        same_intervention,
        different_intervention,
    )


# ============================================================================
# VOCABULARY
# ============================================================================

def load_vocabulary():
    with open(
        BASE_VOCABULARY_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if "token_to_id" not in data:
        raise KeyError(
            "V7.5 vocabulary must contain token_to_id."
        )

    token_to_id = {
        str(token): int(index)
        for token, index in data["token_to_id"].items()
    }

    return token_to_id


# ============================================================================
# SAVE VOCABULARY
# ============================================================================

def save_vocabulary(token_to_id):
    id_to_token = {
        str(index): token
        for token, index in token_to_id.items()
    }

    data = {
        "version": "7.7",
        "vocabulary_size": len(token_to_id),
        "token_to_id": token_to_id,
        "id_to_token": id_to_token,
    }

    with open(
        OUTPUT_VOCABULARY,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================================
# MODEL
# ============================================================================

def create_model(vocab_size):
    model = SemanticPairTransformerV7(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
        num_segments=2,
    )

    return model.to(DEVICE)


# ============================================================================
# TRAINING
# ============================================================================

def train_model(
    model,
    dataloader,
):
    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    model.train()

    for epoch in range(
        1,
        EPOCHS + 1,
    ):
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

        average_loss = (
            total_loss / total
        )

        accuracy = (
            correct / total * 100
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {average_loss:.6f} | "
            f"Accuracy: {accuracy:.2f}%"
        )


# ============================================================================
# MAIN
# ============================================================================

def main():

    print("=" * 72)
    print(
        "V7.7 BALANCED SEMANTIC SEPARATION "
        "INTERVENTION TRAINING"
    )
    print("=" * 72)

    print()
    print(f"Device: {DEVICE}")
    print(f"Seed: {SEED}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")

    # ------------------------------------------------------------------------
    # Load base
    # ------------------------------------------------------------------------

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
        f"(SAME={base_same}, "
        f"DIFFERENT={base_different})"
    )

    # ------------------------------------------------------------------------
    # Load hard negatives
    # ------------------------------------------------------------------------

    hard_negatives = load_hard_negatives()

    print(
        f"Available hard-negative DIFFERENT pairs: "
        f"{len(hard_negatives)}"
    )

    # ------------------------------------------------------------------------
    # Build intervention dataset
    # ------------------------------------------------------------------------

    (
        training_records,
        same_intervention,
        different_intervention,
    ) = build_v7_7_dataset(
        base_records,
        hard_negatives,
    )

    training_same = sum(
        record["label"] == 1
        for record in training_records
    )

    training_different = sum(
        record["label"] == 0
        for record in training_records
    )

    print()
    print(
        "V7.7 BALANCED INTERVENTION:"
    )

    print(
        f"SAME intervention added: "
        f"{len(same_intervention)}"
    )

    print(
        f"DIFFERENT intervention added: "
        f"{len(different_intervention)}"
    )

    print()
    print(
        f"Training dataset: {len(training_records)} "
        f"(SAME={training_same}, "
        f"DIFFERENT={training_different})"
    )

    # ------------------------------------------------------------------------
    # Verify intervention balance
    # ------------------------------------------------------------------------

    if len(same_intervention) != len(
        different_intervention
    ):
        raise RuntimeError(
            "V7.7 intervention is not balanced."
        )

    print(
        "Intervention balance: PASS"
    )

    # ------------------------------------------------------------------------
    # Vocabulary
    # ------------------------------------------------------------------------

    token_to_id = load_vocabulary()

    print()
    print(
        f"Vocabulary size: "
        f"{len(token_to_id)}"
    )

    print(
        f"<SEP>: "
        f"{token_to_id.get('<SEP>')}"
    )

    # ------------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------------

    tokenizer = DirectPairTokenizer(
        token_to_id
    )

    # ------------------------------------------------------------------------
    # Dataset / DataLoader
    # ------------------------------------------------------------------------

    dataset = SemanticPairDataset(
        training_records,
        tokenizer,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    # ------------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------------

    model = create_model(
        vocab_size=len(token_to_id)
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"Model parameters: "
        f"{parameter_count:,}"
    )

    # ------------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------------

    print()
    print("-" * 72)
    print("TRAINING")
    print("-" * 72)

    train_model(
        model,
        dataloader,
    )

    # ------------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------------

    torch.save(
        model.state_dict(),
        OUTPUT_CHECKPOINT,
    )

    save_vocabulary(
        token_to_id
    )

    # ------------------------------------------------------------------------
    # Final
    # ------------------------------------------------------------------------

    print()
    print("=" * 72)
    print("V7.7 TRAINING COMPLETE")
    print("=" * 72)

    print()
    print(
        f"Checkpoint saved: "
        f"{OUTPUT_CHECKPOINT.name}"
    )

    print(
        f"Vocabulary saved: "
        f"{OUTPUT_VOCABULARY.name}"
    )

    print()
    print(
        f"Base pairs: {len(base_records)}"
    )

    print(
        f"Training pairs: "
        f"{len(training_records)}"
    )

    print(
        f"SAME: {training_same}"
    )

    print(
        f"DIFFERENT: {training_different}"
    )

    print()
    print(
        f"SAME intervention: "
        f"+{len(same_intervention)}"
    )

    print(
        f"DIFFERENT intervention: "
        f"+{len(different_intervention)}"
    )

    print()
    print(
        "Symmetry augmentation: NO"
    )

    print(
        "Protected benchmark used: NO"
    )

    print(
        "Protected benchmark modified: NO"
    )

    print(
        "V7.5 checkpoint preserved: YES"
    )

    print(
        "V7.6 checkpoint preserved: YES"
    )

    print(
        "V7.6b checkpoint preserved: YES"
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()