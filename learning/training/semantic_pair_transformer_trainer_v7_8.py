
import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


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

HARD_NEGATIVE_FILE = (
    "semantic_hard_negative_v5_pairs.jsonl"
)

BASE_VOCABULARY_FILE = (
    AI_CORE_DIR
    / "semantic_pair_transformer_v7_5_vocabulary.json"
)

OUTPUT_CHECKPOINT = (
    AI_CORE_DIR
    / "semantic_pair_transformer_v7_8.pt"
)

OUTPUT_VOCABULARY = (
    AI_CORE_DIR
    / "semantic_pair_transformer_v7_8_vocabulary.json"
)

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


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def normalize_label(value):
    if isinstance(value, str):
        value = value.strip().upper()

        if value == "SAME":
            return 1

        if value == "DIFFERENT":
            return 0

    if isinstance(value, (int, float)):
        if value == 1:
            return 1

        if value == 0:
            return 0

    raise ValueError(
        f"Unsupported semantic label: {value!r}"
    )


def load_jsonl_pairs(
    filename,
    require_different=False,
):
    path = DATASET_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            if not line.strip():
                continue

            raw = json.loads(line)
            pair = None

            for key_a, key_b in (
                ("text_a", "text_b"),
                ("sentence_a", "sentence_b"),
            ):
                if (
                    isinstance(raw.get(key_a), str)
                    and isinstance(raw.get(key_b), str)
                ):
                    pair = (
                        raw[key_a].strip(),
                        raw[key_b].strip(),
                    )
                    break

            if pair is None:
                raise ValueError(
                    f"{filename}:{line_number}: "
                    "missing text pair fields"
                )

            label = normalize_label(
                raw.get("label")
            )

            if require_different and label != 0:
                raise ValueError(
                    f"{filename}:{line_number}: "
                    "hard-negative records must all "
                    "have DIFFERENT label"
                )

            records.append({
                "text_a": pair[0],
                "text_b": pair[1],
                "label": label,
                "source": filename,
                "line": line_number,
            })

    return records


def load_training_records():
    base_records = []

    for filename in BASE_TRAINING_FILES:
        base_records.extend(
            load_jsonl_pairs(filename)
        )

    hard_negatives = load_jsonl_pairs(
        HARD_NEGATIVE_FILE,
        require_different=True,
    )

    base_counts = Counter(
        item["label"]
        for item in base_records
    )

    hard_counts = Counter(
        item["label"]
        for item in hard_negatives
    )

    # Verify the exact V7.5 baseline composition.
    if len(base_records) != 344:
        raise ValueError(
            f"Expected 344 V7.5 base records, "
            f"found {len(base_records)}. "
            "Stop and inspect dataset files."
        )

    if base_counts != Counter({
        1: 253,
        0: 91,
    }):
        raise ValueError(
            "Unexpected V7.5 base label distribution: "
            f"{dict(base_counts)}; "
            "expected SAME=253, DIFFERENT=91."
        )

    if len(hard_negatives) != 20:
        raise ValueError(
            f"Expected 20 hard negatives, "
            f"found {len(hard_negatives)}."
        )

    if hard_counts != Counter({0: 20}):
        raise ValueError(
            "Hard-negative file must contain "
            f"20 DIFFERENT pairs: {dict(hard_counts)}"
        )

    # V7.8 intervention:
    # V7.5 baseline + 20 DIFFERENT hard negatives.
    # No extra SAME duplicates are added.
    records = base_records + hard_negatives

    final_counts = Counter(
        item["label"]
        for item in records
    )

    if (
        len(records) != 364
        or final_counts != Counter({
            1: 253,
            0: 111,
        })
    ):
        raise ValueError(
            "V7.8 dataset composition check failed: "
            f"total={len(records)}, "
            f"labels={dict(final_counts)}"
        )

    return records


def load_vocabulary():
    if not BASE_VOCABULARY_FILE.exists():
        raise FileNotFoundError(
            "Base vocabulary not found: "
            f"{BASE_VOCABULARY_FILE}"
        )

    with BASE_VOCABULARY_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        vocab_data = json.load(file)

    mapping = vocab_data.get("token_to_id")

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(
            "V7.5 vocabulary must contain "
            "a non-empty token_to_id mapping."
        )

    token_to_id = {
        str(token): int(token_id)
        for token, token_id in mapping.items()
    }

    expected_ids = set(range(len(token_to_id)))

    if set(token_to_id.values()) != expected_ids:
        raise ValueError(
            "Vocabulary token IDs must be "
            "contiguous from zero."
        )

    # Build a separate V7.8 vocabulary object.
    # The V7.5 vocabulary file remains untouched.
    output_data = {
        "version": "7.8",
        "vocabulary_size": len(token_to_id),
        "token_to_id": token_to_id,
        "id_to_token": {
            str(token_id): token
            for token, token_id in token_to_id.items()
        },
    }

    return token_to_id, output_data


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
                    "Tokenizer returned inconsistent "
                    "pair tensor lengths."
                )

            self.items.append({
                "token_ids": token_ids,
                "segment_ids": segment_ids,
                "attention_mask": attention_mask,
                "label": float(record["label"]),
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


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
            item["token_ids"]
            + [pad_id] * padding
        )

        segment_ids_batch.append(
            item["segment_ids"]
            + [0] * padding
        )

        attention_mask_batch.append(
            item["attention_mask"]
            + [0] * padding
        )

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
            attention_mask_batch,
            dtype=torch.long,
        ),
        "labels": torch.tensor(
            labels_batch,
            dtype=torch.float32,
        ),
    }


def main():
    set_seed(SEED)

    AI_CORE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 76)
    print(
        "SEMANTIC PAIR TRANSFORMER V7.8 "
        "— CONTROLLED TRAINING"
    )
    print("=" * 76)

    print(
        "Experiment: V7.5 base + DIFFERENT "
        "hard negatives only"
    )
    print("No additional SAME duplicates.")
    print("Protected evaluation benchmarks are not loaded.")
    print("Existing checkpoints will not be overwritten.")
    print()

    # Never overwrite existing experiment outputs.
    if (
        OUTPUT_CHECKPOINT.exists()
        or OUTPUT_VOCABULARY.exists()
    ):
        raise FileExistsError(
            "V7.8 output already exists. "
            "Refusing to overwrite it:\n"
            f"{OUTPUT_CHECKPOINT}\n"
            f"{OUTPUT_VOCABULARY}\n"
            "Preserve existing files and choose "
            "a new version/path if needed."
        )

    records = load_training_records()

    counts = Counter(
        item["label"]
        for item in records
    )

    print("Base training files:")

    for filename in BASE_TRAINING_FILES:
        print("  ", filename)

    print(
        "Added intervention file:",
        HARD_NEGATIVE_FILE,
    )

    print("Total training pairs:", len(records))
    print("SAME:", counts[1])
    print("DIFFERENT:", counts[0])
    print("Device:", DEVICE)
    print("Seed:", SEED)
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)
    print()

    token_to_id, output_vocab_data = (
        load_vocabulary()
    )

    tokenizer = build_tokenizer(token_to_id)

    pad_id = token_to_id.get("<PAD>")

    if pad_id is None:
        raise ValueError(
            "Vocabulary is missing the <PAD> token."
        )

    if "<SEP>" not in token_to_id:
        raise ValueError(
            "Vocabulary is missing the <SEP> token."
        )

    dataset = SemanticPairDataset(
        records,
        tokenizer,
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        collate_fn=lambda items: collate_batch(
            items,
            pad_id,
        ),
    )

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

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    print("Vocabulary size:", len(token_to_id))
    print("Model parameters:", parameter_count)
    print("Starting training...\n")

    for epoch in range(1, EPOCHS + 1):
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
                "labels"
            ].to(DEVICE)

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                token_ids,
                segment_ids,
                attention_mask=attention_mask,
            ).reshape(-1)

            loss = criterion(
                logits,
                labels,
            )

            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            predictions = (
                logits.detach() > 0
            ).float()

            correct += int(
                (predictions == labels)
                .sum()
                .item()
            )

            total += batch_size

        average_loss = (
            total_loss / max(total, 1)
        )

        accuracy = (
            100.0 * correct / max(total, 1)
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {average_loss:.6f} | "
            f"Training accuracy: {accuracy:.2f}%"
        )

    # Save a state_dict compatible with the project's
    # existing V7 model-loading implementation.
    torch.save(
        model.state_dict(),
        OUTPUT_CHECKPOINT,
    )

    with OUTPUT_VOCABULARY.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output_vocab_data,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 76)
    print("V7.8 TRAINING COMPLETE")
    print("=" * 76)

    print("Training pairs:", len(records))
    print("SAME:", counts[1])
    print("DIFFERENT:", counts[0])
    print("Checkpoint:", OUTPUT_CHECKPOINT)
    print("Vocabulary:", OUTPUT_VOCABULARY)
    print(
        "No protected benchmark was used during training."
    )
    print(
        "V7.5 and V7.7 checkpoints were not modified."
    )

    print("=" * 76)


if __name__ == "__main__":
    main()
