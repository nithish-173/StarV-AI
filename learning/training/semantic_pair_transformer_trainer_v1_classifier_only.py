
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


# ------------------------------------------------------------
# PROJECT PATHS AND IMPORT FIX
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "learning" / "dataset"
CORE = ROOT / "ai_core"


# ------------------------------------------------------------
# DATASETS
# ------------------------------------------------------------

BASE_FILES = [
    "semantic_pairs.jsonl",
    "paraphrase_pairs.jsonl",
    "semantic_targeted_v3_pairs.jsonl",
    "semantic_positive_augmentation_v7_1.jsonl",
    "semantic_targeted_v7_2_pairs.jsonl",
    "semantic_entity_generalization_v7_4.jsonl",
    "semantic_relation_equivalence_v7_5.jsonl",
]

EXPANSION_FILE = "semantic_expansion_v1_approved.jsonl"


# ------------------------------------------------------------
# CHECKPOINTS AND OUTPUTS
# ------------------------------------------------------------

BASE_MODEL = CORE / "semantic_pair_transformer_v7_5.pt"
BASE_VOCAB = CORE / "semantic_pair_transformer_v7_5_vocabulary.json"

OUT_MODEL = CORE / "semantic_pair_transformer_v1_classifier_only.pt"
OUT_VOCAB = CORE / "semantic_pair_transformer_v1_classifier_only_vocabulary.json"
REPORT = (
    ROOT / "learning" / "training"
    / "semantic_pair_transformer_v1_classifier_only_report.json"
)


# ------------------------------------------------------------
# TRAINING CONFIGURATION
# ------------------------------------------------------------

SEED = 42
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 1e-5

MAX_SEQUENCE_LENGTH = 256
EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
DROPOUT = 0.1

DEVICE = torch.device("cpu")


# ------------------------------------------------------------
# DATA PARSING
# ------------------------------------------------------------

def get_field(row, keys):
    for key in keys:
        if key in row:
            return row[key]
    return None


def normalize_label(value, source, line):
    if isinstance(value, bool):
        return int(value)

    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)

    if isinstance(value, str):
        labels = {
            "1": 1,
            "TRUE": 1,
            "SAME": 1,
            "EQUIVALENT": 1,
            "POSITIVE": 1,
            "0": 0,
            "FALSE": 0,
            "DIFFERENT": 0,
            "NOT_SAME": 0,
            "NON_EQUIVALENT": 0,
            "NEGATIVE": 0,
        }

        normalized = labels.get(value.strip().upper())

        if normalized is not None:
            return normalized

    raise ValueError(
        f"{source}:{line}: unsupported label {value!r}"
    )


def load_jsonl(filename):
    path = DATA / filename

    if not path.is_file():
        raise FileNotFoundError(f"Dataset missing: {path}")

    records = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{filename}:{line_number}: invalid JSON"
                ) from exc

            if not isinstance(row, dict):
                raise ValueError(
                    f"{filename}:{line_number}: expected JSON object"
                )

            text_a = get_field(
                row,
                (
                    "text_a", "sentence1", "sentence_1", "text1",
                    "premise", "left", "text_1", "input_a",
                    "sentence_a", "text", "sentence", "input",
                ),
            )

            text_b = get_field(
                row,
                (
                    "text_b", "sentence2", "sentence_2", "text2",
                    "hypothesis", "right", "text_2", "input_b",
                    "sentence_b", "paraphrase", "candidate", "pair_text",
                ),
            )

            raw_label = get_field(
                row,
                (
                    "label", "same", "is_same", "is_equivalent",
                    "target_label", "similar",
                ),
            )

            if not isinstance(text_a, str) or not text_a.strip():
                raise ValueError(
                    f"{filename}:{line_number}: missing first text"
                )

            if not isinstance(text_b, str) or not text_b.strip():
                raise ValueError(
                    f"{filename}:{line_number}: missing second text"
                )

            if raw_label is None:
                raise ValueError(
                    f"{filename}:{line_number}: missing label"
                )

            records.append(
                {
                    "text_a": text_a.strip(),
                    "text_b": text_b.strip(),
                    "label": normalize_label(
                        raw_label, filename, line_number
                    ),
                    "source": filename,
                    "line": line_number,
                }
            )

    if not records:
        raise ValueError(f"{filename}: no records found")

    return records


# ------------------------------------------------------------
# DATASET AUDIT AND IN-MEMORY DEDUPLICATION
# ------------------------------------------------------------

def pair_key(record):
    a = " ".join(record["text_a"].casefold().split())
    b = " ".join(record["text_b"].casefold().split())

    return tuple(sorted((a, b)))


def audit_and_deduplicate(records):
    groups = defaultdict(list)

    for record in records:
        groups[pair_key(record)].append(record)

    conflicts = []
    duplicates = []

    for key, items in groups.items():
        labels = {item["label"] for item in items}

        if len(labels) > 1:
            conflicts.append(
                {
                    "pair": list(key),
                    "sources": [
                        f'{item["source"]}:{item["line"]}'
                        for item in items
                    ],
                }
            )

        if len(items) > 1:
            duplicates.append(
                {
                    "pair": list(key),
                    "count": len(items),
                    "labels": sorted(labels),
                    "sources": [
                        f'{item["source"]}:{item["line"]}'
                        for item in items
                    ],
                }
            )

    if conflicts:
        raise ValueError(
            "Conflicting labels for duplicate unordered pairs. "
            f"Resolve before training: {conflicts[:5]}"
        )

    # Only deduplicate in memory. Source JSONL files are not modified.
    unique_records = [items[0] for items in groups.values()]
    counts = Counter(item["label"] for item in unique_records)

    if not counts[0] or not counts[1]:
        raise ValueError(
            f"Both labels required after deduplication: {counts}"
        )

    return unique_records, {
        "raw_records": len(records),
        "unique_records": len(unique_records),
        "duplicate_groups": len(duplicates),
        "duplicate_extra_rows": sum(
            item["count"] - 1 for item in duplicates
        ),
        "duplicate_details": duplicates,
        "SAME": counts[1],
        "DIFFERENT": counts[0],
        "conflicting_pair_groups": 0,
        "source_counts_raw": dict(
            Counter(item["source"] for item in records)
        ),
    }


# ------------------------------------------------------------
# TOKENIZER AND VOCABULARY
# ------------------------------------------------------------

def load_tokenizer():
    from learning.dataset.semantic_pair_tokenizer_v7 import (
        SemanticPairTokenizerV7,
    )

    with BASE_VOCAB.open("r", encoding="utf-8") as file:
        vocab_data = json.load(file)

    mapping = vocab_data.get("token_to_id")

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Invalid V7.5 token_to_id vocabulary")

    token_to_id = {
        str(token): int(token_id)
        for token, token_id in mapping.items()
    }

    if set(token_to_id.values()) != set(range(len(token_to_id))):
        raise ValueError(
            "Vocabulary IDs must be contiguous from zero"
        )

    for special in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", "<SEP>"):
        if special not in token_to_id:
            raise ValueError(f"Missing special token: {special}")

    tokenizer = SemanticPairTokenizerV7()
    tokenizer.token_to_id = dict(token_to_id)
    tokenizer.id_to_token = {
        token_id: token
        for token, token_id in token_to_id.items()
    }

    output_vocab = {
        "version": "v1-classifier-only",
        "vocabulary_size": len(token_to_id),
        "token_to_id": token_to_id,
        "id_to_token": {
            str(token_id): token
            for token, token_id in token_to_id.items()
        },
    }

    return tokenizer, token_to_id, output_vocab


# ------------------------------------------------------------
# PYTORCH DATASET
# ------------------------------------------------------------

class PairDataset(Dataset):
    def __init__(self, records, tokenizer, vocab_size):
        self.items = []

        for record in records:
            encoded = tokenizer.encode_pair(
                record["text_a"],
                record["text_b"],
            )

            ids = list(encoded["token_ids"])[
                :MAX_SEQUENCE_LENGTH
            ]
            segments = list(encoded["segment_ids"])[
                :MAX_SEQUENCE_LENGTH
            ]
            mask = list(encoded["attention_mask"])[
                :MAX_SEQUENCE_LENGTH
            ]

            if not ids or not (
                len(ids) == len(segments) == len(mask)
            ):
                raise ValueError(
                    "Tokenizer returned invalid sequence arrays"
                )

            if any(token_id < 0 or token_id >= vocab_size
                   for token_id in ids):
                raise ValueError(
                    "Token ID outside vocabulary range"
                )

            if any(value not in (0, 1)
                   for value in segments + mask):
                raise ValueError(
                    "Invalid segment ID or attention mask"
                )

            self.items.append(
                {
                    "token_ids": ids,
                    "segment_ids": segments,
                    "attention_mask": mask,
                    "label": int(record["label"]),
                }
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate_batch(items, pad_id):
    max_length = max(
        len(item["token_ids"]) for item in items
    )

    token_ids = []
    segment_ids = []
    masks = []
    labels = []

    for item in items:
        padding = max_length - len(item["token_ids"])

        token_ids.append(
            item["token_ids"] + [pad_id] * padding
        )
        segment_ids.append(
            item["segment_ids"] + [0] * padding
        )
        masks.append(
            item["attention_mask"] + [0] * padding
        )
        labels.append(float(item["label"]))

    return {
        "token_ids": torch.tensor(
            token_ids, dtype=torch.long
        ),
        "segment_ids": torch.tensor(
            segment_ids, dtype=torch.long
        ),
        "attention_mask": torch.tensor(
            masks, dtype=torch.long
        ),
        "labels": torch.tensor(
            labels, dtype=torch.float32
        ),
    }


# ------------------------------------------------------------
# SAFE ARTIFACT SAVING
# ------------------------------------------------------------

def save_artifacts_safely(model, output_vocab, report):
    """Write and validate temporary files before publishing outputs.

    Each same-filesystem rename is atomic individually. Publishing all
    three artifacts together is not a single atomic transaction.
    """

    final_paths = (OUT_MODEL, OUT_VOCAB, REPORT)

    for path in final_paths:
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite artifact: {path}"
            )

    for path in final_paths:
        path.parent.mkdir(parents=True, exist_ok=True)

    temp_paths = []
    published_paths = []

    try:
        for final_path in final_paths:
            fd, temp_name = tempfile.mkstemp(
                prefix=final_path.name + ".",
                suffix=".tmp",
                dir=str(final_path.parent),
            )
            os.close(fd)
            temp_paths.append(Path(temp_name))

        # Write temporary checkpoint.
        with temp_paths[0].open("wb") as file:
            torch.save(model.state_dict(), file)

        # Write temporary vocabulary.
        with temp_paths[1].open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(
                output_vocab,
                file,
                ensure_ascii=False,
                indent=2,
            )

        # Write temporary report.
        with temp_paths[2].open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(
                report,
                file,
                ensure_ascii=False,
                indent=2,
            )

        # Validate temporary checkpoint.
        state = torch.load(
            temp_paths[0],
            map_location="cpu",
            weights_only=True,
        )

        if not isinstance(state, dict):
            raise ValueError(
                "Temporary checkpoint validation failed"
            )

        # Validate temporary vocabulary.
        with temp_paths[1].open(
            "r", encoding="utf-8"
        ) as file:
            vocab_check = json.load(file)

        if vocab_check.get("token_to_id") != output_vocab["token_to_id"]:
            raise ValueError(
                "Temporary vocabulary validation failed"
            )

        # Validate temporary report.
        with temp_paths[2].open(
            "r", encoding="utf-8"
        ) as file:
            report_check = json.load(file)

        if report_check.get("experiment") != report["experiment"]:
            raise ValueError(
                "Temporary report validation failed"
            )

        # Check all destinations before publishing.
        for final_path in final_paths:
            if final_path.exists():
                raise FileExistsError(
                    f"Refusing to overwrite artifact: {final_path}"
                )

        # Publish one file at a time. If publication fails partway,
        # the exception reports any files already published.
        for temp_path, final_path in zip(
            temp_paths, final_paths
        ):
            if final_path.exists():
                raise FileExistsError(
                    f"Refusing to overwrite artifact: {final_path}"
                )

            os.rename(temp_path, final_path)
            published_paths.append(final_path)

    except Exception:
        print("ERROR: artifact saving failed.")

        if published_paths:
            print(
                "Some final artifacts may already have been published:"
            )
            for path in published_paths:
                print(path)

        raise

    finally:
        for temp_path in temp_paths:
            try:
                if temp_path.exists():
                    temp_path.unlink()
            except OSError:
                print(
                    "Could not remove temporary file:",
                    temp_path,
                )


# ------------------------------------------------------------
# MAIN TRAINING FUNCTION
# ------------------------------------------------------------

def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    # Refuse to start if output artifacts already exist.
    for path in (OUT_MODEL, OUT_VOCAB, REPORT):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing artifact: {path}"
            )

    # Protect the original V7.5 files.
    for path in (BASE_MODEL, BASE_VOCAB):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required V7.5 artifact missing: {path}"
            )

    print("Loading base datasets and approved expansion...")

    raw_records = []
    filenames = BASE_FILES + [EXPANSION_FILE]

    for filename in filenames:
        loaded = load_jsonl(filename)
        print(f"  {filename}: {len(loaded)} records")
        raw_records.extend(loaded)

    records, dataset_report = audit_and_deduplicate(
        raw_records
    )

    print("\nRaw records:", dataset_report["raw_records"])
    print("Unique records:", dataset_report["unique_records"])
    print("SAME:", dataset_report["SAME"])
    print("DIFFERENT:", dataset_report["DIFFERENT"])
    print("Duplicate groups:", dataset_report["duplicate_groups"])
    print(
        "Duplicate extra rows:",
        dataset_report["duplicate_extra_rows"],
    )

    tokenizer, token_to_id, output_vocab = load_tokenizer()
    pad_id = token_to_id["<PAD>"]

    dataset = PairDataset(
        records,
        tokenizer,
        len(token_to_id),
    )

    counts = Counter(
        item["label"] for item in dataset.items
    )

    sample_weights = [
        1.0 / counts[item["label"]]
        for item in dataset.items
    ]

    generator = torch.Generator().manual_seed(SEED)

    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        collate_fn=lambda items: collate_batch(
            items, pad_id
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

    # Strict loading preserves the architecture compatibility check.
    state = torch.load(
        BASE_MODEL,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state, strict=True)

    # Classifier-only experiment: freeze every parameter outside the head.
    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    total = sum(p.numel() for p in model.parameters())

    if trainable == 0:
        raise RuntimeError("No trainable classifier parameters found.")

    print(f"Trainable parameters: {trainable:,} / {total:,}")

    print("\nV7.5 checkpoint loaded strictly.")

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.classifier.parameters(),
        lr=LEARNING_RATE,
    )

    epoch_history = []

    print("\nTraining configuration:")
    print(
        f"Device={DEVICE}, epochs={EPOCHS}, "
        f"batch_size={BATCH_SIZE}"
    )
    print(
        f"Learning rate={LEARNING_RATE}, seed={SEED}"
    )
    print("Protected benchmark loaded: NO")
    print("\nStarting training...")

    for epoch in range(1, EPOCHS + 1):
        model.eval()
        model.classifier.train()

        total_loss = 0.0
        total_seen = 0
        correct = 0
        sampled_counts = Counter()

        for batch in loader:
            ids = batch["token_ids"].to(DEVICE)
            segments = batch["segment_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            sampled_counts.update(
                int(value) for value in labels.tolist()
            )

            optimizer.zero_grad(set_to_none=True)

            logits = model(
                ids,
                segments,
                attention_mask=mask,
            ).reshape(-1)

            loss = criterion(logits, labels)

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite loss; stopping training safely"
                )

            loss.backward()
            optimizer.step()

            size = labels.size(0)
            total_loss += loss.item() * size
            total_seen += size

            correct += int(
                (
                    (logits.detach() >= 0).float() == labels
                ).sum().item()
            )

        epoch_result = {
            "epoch": epoch,
            "mean_loss": total_loss / max(total_seen, 1),
            "sampled_accuracy": correct / max(total_seen, 1),
            "sampled_same": sampled_counts[1],
            "sampled_different": sampled_counts[0],
        }

        epoch_history.append(epoch_result)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"loss={epoch_result['mean_loss']:.6f} | "
            f"sampled accuracy="
            f"{epoch_result['sampled_accuracy']:.2%} | "
            f"SAME={sampled_counts[1]} | "
            f"DIFFERENT={sampled_counts[0]}"
        )

    # Prepare experiment report.
    report = {
        "experiment": "Personal-AI V1 classifier-only training",
        "seed": SEED,
        "device": str(DEVICE),
        "base_checkpoint": str(BASE_MODEL.relative_to(ROOT)),
        "base_vocabulary": str(BASE_VOCAB.relative_to(ROOT)),
        "output_checkpoint": str(OUT_MODEL.relative_to(ROOT)),
        "output_vocabulary": str(OUT_VOCAB.relative_to(ROOT)),
        "training_files": filenames,
        "dataset_audit": dataset_report,
        "configuration": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_sequence_length": MAX_SEQUENCE_LENGTH,
            "embedding_dim": EMBEDDING_DIM,
            "num_heads": NUM_HEADS,
            "num_layers": NUM_LAYERS,
            "feedforward_dim": FEEDFORWARD_DIM,
            "dropout": DROPOUT,
            "loss": "BCEWithLogitsLoss",
            "sampling": "WeightedRandomSampler with replacement",
        },
        "epoch_history": epoch_history,
        "protected_benchmark_loaded": False,
        "warning": (
            "Training metrics are sampled training metrics, not an "
            "independent measure of generalization. Evaluate separately."
        ),
    }

    save_artifacts_safely(
        model,
        output_vocab,
        report,
    )

    print("\nTraining completed.")
    print("Checkpoint:", OUT_MODEL)
    print("Vocabulary:", OUT_VOCAB)
    print("Report:", REPORT)
    print("Protected benchmark was not loaded.")
    print(
        "Evaluate this checkpoint before considering it a champion."
    )


if __name__ == "__main__":
    main()
