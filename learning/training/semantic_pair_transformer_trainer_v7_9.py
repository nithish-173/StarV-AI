
import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


# =========================================================
# Project paths
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET_DIR = ROOT / "learning" / "dataset"
AI_CORE_DIR = ROOT / "ai_core"

BASE_TRAINING_FILES = [
    "semantic_pairs.jsonl",
    "paraphrase_pairs.jsonl",
    "semantic_targeted_v3_pairs.jsonl",
    "semantic_positive_augmentation_v7_1.jsonl",
    "semantic_targeted_v7_2_pairs.jsonl",
    "semantic_entity_generalization_v7_4.jsonl",
    "semantic_relation_equivalence_v7_5.jsonl",
]

HARD_NEGATIVE_FILE = "semantic_hard_negative_v5_pairs.jsonl"

BASE_CHECKPOINT = (
    AI_CORE_DIR / "semantic_pair_transformer_v7_5.pt"
)

BASE_VOCABULARY = (
    AI_CORE_DIR
    / "semantic_pair_transformer_v7_5_vocabulary.json"
)

OUTPUT_CHECKPOINT = (
    AI_CORE_DIR / "semantic_pair_transformer_v7_9.pt"
)

OUTPUT_VOCABULARY = (
    AI_CORE_DIR / "semantic_pair_transformer_v7_9_vocabulary.json"
)


# =========================================================
# Training configuration
# =========================================================

SEED = 42
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 0.00001
MAX_SEQUENCE_LENGTH = 256

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
DROPOUT = 0.1

DEVICE = torch.device("cpu")


# =========================================================
# Reproducibility
# =========================================================

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


# =========================================================
# Label normalization
# =========================================================

def normalize_label(value):
    if isinstance(value, str):
        value = value.strip().upper()

        if value == "SAME":
            return 1

        if value == "DIFFERENT":
            return 0

    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
    ):
        if value == 1:
            return 1

        if value == 0:
            return 0

    raise ValueError(
        f"Unsupported semantic label: {value!r}"
    )


# =========================================================
# Dataset loading
# =========================================================

def load_jsonl_pairs(filename, source, require_different=False):
    path = DATASET_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            raw = json.loads(line)

            if (
                isinstance(raw.get("text_a"), str)
                and isinstance(raw.get("text_b"), str)
            ):
                text_a = raw["text_a"].strip()
                text_b = raw["text_b"].strip()

            elif (
                isinstance(raw.get("sentence_a"), str)
                and isinstance(raw.get("sentence_b"), str)
            ):
                text_a = raw["sentence_a"].strip()
                text_b = raw["sentence_b"].strip()

            else:
                raise ValueError(
                    f"{filename}:{line_number}: "
                    "missing text pair fields"
                )

            if not text_a or not text_b:
                raise ValueError(
                    f"{filename}:{line_number}: "
                    "empty sentence detected"
                )

            if "label" not in raw:
                raise ValueError(
                    f"{filename}:{line_number}: missing label"
                )

            label = normalize_label(raw["label"])

            if require_different and label != 0:
                raise ValueError(
                    f"{filename}:{line_number}: "
                    "hard negatives must all be DIFFERENT"
                )

            records.append({
                "text_a": text_a,
                "text_b": text_b,
                "label": label,
                "source": source,
                "line": line_number,
            })

    return records


def load_training_records():
    base_records = []

    for filename in BASE_TRAINING_FILES:
        base_records.extend(
            load_jsonl_pairs(
                filename,
                source=filename,
            )
        )

    hard_negatives = load_jsonl_pairs(
        HARD_NEGATIVE_FILE,
        source="HARD_NEGATIVE",
        require_different=True,
    )

    base_counts = Counter(
        record["label"]
        for record in base_records
    )

    hard_counts = Counter(
        record["label"]
        for record in hard_negatives
    )

    # Verify the experiment uses the intended datasets.
    if len(base_records) != 344:
        raise ValueError(
            f"Expected 344 base records; "
            f"found {len(base_records)}."
        )

    if base_counts != Counter({1: 253, 0: 91}):
        raise ValueError(
            "Unexpected base label distribution: "
            f"{dict(base_counts)}"
        )

    if len(hard_negatives) != 20:
        raise ValueError(
            f"Expected 20 hard negatives; "
            f"found {len(hard_negatives)}."
        )

    if hard_counts != Counter({0: 20}):
        raise ValueError(
            "Hard-negative dataset must contain "
            f"20 DIFFERENT records: {dict(hard_counts)}"
        )

    # Keep the original data intact and append the intervention.
    records = base_records + hard_negatives

    final_counts = Counter(
        record["label"]
        for record in records
    )

    if (
        len(records) != 364
        or final_counts != Counter({1: 253, 0: 111})
    ):
        raise ValueError(
            "V7.9 dataset composition check failed: "
            f"total={len(records)}, "
            f"labels={dict(final_counts)}"
        )

    return records


# =========================================================
# Load vocabulary
# =========================================================

def load_vocabulary():
    if not BASE_VOCABULARY.is_file():
        raise FileNotFoundError(
            f"V7.5 vocabulary not found: {BASE_VOCABULARY}"
        )

    with BASE_VOCABULARY.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    mapping = data.get("token_to_id")

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(
            "V7.5 vocabulary has no valid token_to_id mapping."
        )

    token_to_id = {
        str(token): int(token_id)
        for token, token_id in mapping.items()
    }

    if set(token_to_id.values()) != set(
        range(len(token_to_id))
    ):
        raise ValueError(
            "Vocabulary token IDs must be contiguous from zero."
        )

    for special_token in (
        "<PAD>",
        "<UNK>",
        "<BOS>",
        "<EOS>",
        "<SEP>",
    ):
        if special_token not in token_to_id:
            raise ValueError(
                f"Missing special token: {special_token}"
            )

    output_vocabulary = {
        "version": "7.9",
        "vocabulary_size": len(token_to_id),
        "token_to_id": token_to_id,
        "id_to_token": {
            str(token_id): token
            for token, token_id in token_to_id.items()
        },
    }

    return token_to_id, output_vocabulary


def build_tokenizer(token_to_id):
    from learning.dataset.semantic_pair_tokenizer_v7 import (
        SemanticPairTokenizerV7,
    )

    tokenizer = SemanticPairTokenizerV7()

    tokenizer.token_to_id = dict(token_to_id)

    tokenizer.id_to_token = {
        token_id: token
        for token, token_id in token_to_id.items()
    }

    return tokenizer


# =========================================================
# Dataset class
# =========================================================

class SemanticPairDataset(Dataset):

    def __init__(self, records, tokenizer):
        self.items = []

        for record in records:
            encoded = tokenizer.encode_pair(
                record["text_a"],
                record["text_b"],
            )

            token_ids = list(
                encoded["token_ids"]
            )[:MAX_SEQUENCE_LENGTH]

            segment_ids = list(
                encoded["segment_ids"]
            )[:MAX_SEQUENCE_LENGTH]

            attention_mask = list(
                encoded["attention_mask"]
            )[:MAX_SEQUENCE_LENGTH]

            if not (
                len(token_ids)
                == len(segment_ids)
                == len(attention_mask)
            ):
                raise ValueError(
                    "Tokenizer returned inconsistent sequence lengths."
                )

            if not token_ids:
                raise ValueError(
                    "Tokenizer returned an empty sequence."
                )

            self.items.append({
                "token_ids": token_ids,
                "segment_ids": segment_ids,
                "attention_mask": attention_mask,
                "label": int(record["label"]),
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


# =========================================================
# Batch collation
# =========================================================

def collate_batch(items, pad_id):
    max_length = max(
        len(item["token_ids"])
        for item in items
    )

    token_ids_batch = []
    segment_ids_batch = []
    attention_mask_batch = []
    labels_batch = []

    for item in items:
        padding = (
            max_length - len(item["token_ids"])
        )

        token_ids_batch.append(
            item["token_ids"] + [pad_id] * padding
        )

        segment_ids_batch.append(
            item["segment_ids"] + [0] * padding
        )

        attention_mask_batch.append(
            item["attention_mask"] + [0] * padding
        )

        labels_batch.append(float(item["label"]))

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
            attention_mask_batch,
            dtype=torch.long,
        ),
        "labels": torch.tensor(
            labels_batch,
            dtype=torch.float32,
        ),
    }


# =========================================================
# Main training
# =========================================================

def main():
    set_seed(SEED)
    AI_CORE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("SEMANTIC PAIR TRANSFORMER V7.9")
    print("CONTROLLED FINE-TUNING EXPERIMENT")
    print("=" * 76)

    print("Initialization: V7.5 checkpoint")
    print("Training records: V7.5 base + 20 hard negatives")
    print("Sampling: class-balanced weighted sampling")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {EPOCHS}")
    print("Protected benchmark: NOT loaded")
    print("Existing checkpoints: NOT overwritten")
    print()

    # Never overwrite an earlier experiment.
    if OUTPUT_CHECKPOINT.exists():
        raise FileExistsError(
            f"Refusing to overwrite checkpoint: "
            f"{OUTPUT_CHECKPOINT}"
        )

    if OUTPUT_VOCABULARY.exists():
        raise FileExistsError(
            f"Refusing to overwrite vocabulary: "
            f"{OUTPUT_VOCABULARY}"
        )

    # -----------------------------------------------------
    # Load datasets
    # -----------------------------------------------------

    records = load_training_records()

    counts = Counter(
        record["label"]
        for record in records
    )

    print("Training records:", len(records))
    print("SAME:", counts[1])
    print("DIFFERENT:", counts[0])
    print()

    # -----------------------------------------------------
    # Load vocabulary and tokenizer
    # -----------------------------------------------------

    token_to_id, output_vocabulary = load_vocabulary()

    tokenizer = build_tokenizer(token_to_id)
    pad_id = token_to_id["<PAD>"]

    print("Vocabulary size:", len(token_to_id))

    # -----------------------------------------------------
    # Build dataset
    # -----------------------------------------------------

    dataset = SemanticPairDataset(
        records,
        tokenizer,
    )

    # WeightedRandomSampler draws approximately equal numbers
    # of SAME and DIFFERENT records per epoch.
    #
    # Individual examples are sampled with replacement.
    # This does not change the source dataset on disk.

    sample_weights = [
        1.0 / counts[item["label"]]
        for item in dataset.items
    ]

    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(SEED)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(dataset),
        replacement=True,
        generator=sampler_generator,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        collate_fn=lambda items: collate_batch(
            items,
            pad_id,
        ),
    )

    # -----------------------------------------------------
    # Build model architecture
    # -----------------------------------------------------

    from ai_core.semantic_pair_transformer_v7 import (
        SemanticPairTransformerV7,
    )

    model = SemanticPairTransformerV7(
        vocab_size=len(token_to_id),
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT,
        num_segments=2,
    ).to(DEVICE)

    # -----------------------------------------------------
    # Initialize from V7.5
    # -----------------------------------------------------

    if not BASE_CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"V7.5 checkpoint not found: {BASE_CHECKPOINT}"
        )

    baseline_state = torch.load(
        BASE_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(baseline_state)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Loaded V7.5 weights successfully.")
    print("Model parameters:", parameter_count)
    print("Starting controlled fine-tuning...\n")

    # -----------------------------------------------------
    # Optimizer and loss
    # -----------------------------------------------------

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # -----------------------------------------------------
    # Training loop
    # -----------------------------------------------------

    for epoch in range(1, EPOCHS + 1):
        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        sampled_counts = Counter()

        for batch in loader:
            token_ids = batch["token_ids"].to(DEVICE)
            segment_ids = batch["segment_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            sampled_counts.update(
                int(label)
                for label in labels.tolist()
            )

            optimizer.zero_grad(set_to_none=True)

            logits = model(
                token_ids,
                segment_ids,
                attention_mask=attention_mask,
            ).reshape(-1)

            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            predictions = (
                logits.detach() >= 0
            ).float()

            correct += int(
                (predictions == labels).sum().item()
            )

            total += batch_size

        average_loss = total_loss / max(total, 1)

        sampled_accuracy = (
            100.0 * correct / max(total, 1)
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {average_loss:.6f} | "
            f"Sampled accuracy: {sampled_accuracy:.2f}% | "
            f"Sampled SAME: {sampled_counts[1]} | "
            f"Sampled DIFFERENT: {sampled_counts[0]}"
        )

    # -----------------------------------------------------
    # Save separate V7.9 artifacts
    # -----------------------------------------------------

    # Check again before saving.
    if (
        OUTPUT_CHECKPOINT.exists()
        or OUTPUT_VOCABULARY.exists()
    ):
        raise FileExistsError(
            "V7.9 output appeared during training. "
            "Refusing to overwrite existing artifacts."
        )

    torch.save(
        model.state_dict(),
        OUTPUT_CHECKPOINT,
    )

    with OUTPUT_VOCABULARY.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output_vocabulary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 76)
    print("V7.9 FINE-TUNING COMPLETE")
    print("=" * 76)

    print("Training records:", len(records))
    print("Original SAME records:", 253)
    print("Original DIFFERENT records:", 91)
    print("Added hard negatives:", 20)
    print("Initialization: V7.5 checkpoint")
    print("Learning rate:", LEARNING_RATE)
    print("Epochs:", EPOCHS)
    print("Checkpoint:", OUTPUT_CHECKPOINT)
    print("Vocabulary:", OUTPUT_VOCABULARY)

    print("\nV7.5 checkpoint was not modified.")
    print("V7.8 checkpoint was not modified.")
    print("Training datasets were not modified.")
    print("Protected benchmark was not loaded.")
    print("=" * 76)


if __name__ == "__main__":
    main()
