import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import Adam

from ai_core.semantic_transformer import SemanticTransformer


BASE_DIR = Path(__file__).resolve().parents[2]

VOCAB_PATH = (
    BASE_DIR
    / "ai_core"
    / "semantic_vocabulary_rebuilt.json"
)

SEMANTIC_DATASET = (
    BASE_DIR
    / "learning"
    / "dataset"
    / "semantic_pairs.jsonl"
)

PARAPHRASE_DATASET = (
    BASE_DIR
    / "learning"
    / "dataset"
    / "paraphrase_pairs.jsonl"
)

TARGETED_V3_DATASET = (
    BASE_DIR
    / "learning"
    / "dataset"
    / "semantic_targeted_v3_pairs.jsonl"
)

OUTPUT_MODEL = (
    BASE_DIR
    / "ai_core"
    / "semantic_transformer_paraphrase_v3.pt"
)

OUTPUT_VOCAB = (
    BASE_DIR
    / "ai_core"
    / "semantic_transformer_paraphrase_v3_vocabulary.json"
)


DEVICE = torch.device("cpu")

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FF_DIM = 256
MAX_SEQ_LEN = 128

EPOCHS = 25
LEARNING_RATE = 0.0005


def load_jsonl(path):
    pairs = []

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON in {path.name}, "
                    f"line {line_number}: {e}"
                )

            if "text_a" not in item:
                raise ValueError(
                    f"Missing text_a in {path.name}, "
                    f"line {line_number}"
                )

            if "text_b" not in item:
                raise ValueError(
                    f"Missing text_b in {path.name}, "
                    f"line {line_number}"
                )

            if "label" not in item:
                raise ValueError(
                    f"Missing label in {path.name}, "
                    f"line {line_number}"
                )

            label = int(item["label"])

            if label not in (0, 1):
                raise ValueError(
                    f"Invalid label in {path.name}, "
                    f"line {line_number}: {label}"
                )

            pairs.append(
                {
                    "text_a": item["text_a"],
                    "text_b": item["text_b"],
                    "label": label,
                }
            )

    return pairs


def load_vocab():
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "vocabulary" not in data:
        raise ValueError(
            "Invalid vocabulary file: "
            "missing 'vocabulary' field."
        )

    return data


def build_tokenizer(vocab):
    token_to_id = vocab["vocabulary"]

    pad_id = token_to_id["<PAD>"]
    unk_id = token_to_id["<UNK>"]
    bos_id = token_to_id["<BOS>"]
    eos_id = token_to_id["<EOS>"]

    def tokenize(text):
        import re

        text = text.lower().strip()

        tokens = re.findall(
            r"[a-z0-9]+|[^\w\s]",
            text,
            re.UNICODE,
        )

        return tokens

    def encode(text):
        tokens = tokenize(text)

        ids = [
            token_to_id.get(token, unk_id)
            for token in tokens
        ]

        ids = ids[:MAX_SEQ_LEN - 2]

        ids = [bos_id] + ids + [eos_id]

        if len(ids) < MAX_SEQ_LEN:
            ids += [pad_id] * (
                MAX_SEQ_LEN - len(ids)
            )

        return ids

    return encode


def create_training_pairs():
    semantic_pairs = load_jsonl(
        SEMANTIC_DATASET
    )

    paraphrase_pairs = load_jsonl(
        PARAPHRASE_DATASET
    )

    targeted_pairs = load_jsonl(
        TARGETED_V3_DATASET
    )

    print(
        f"Semantic pairs       : "
        f"{len(semantic_pairs)}"
    )

    print(
        f"Paraphrase pairs     : "
        f"{len(paraphrase_pairs)}"
    )

    print(
        f"Targeted V3 pairs    : "
        f"{len(targeted_pairs)}"
    )

    combined = (
        semantic_pairs
        + paraphrase_pairs
        + targeted_pairs
    )

    same_count = sum(
        1
        for pair in combined
        if pair["label"] == 1
    )

    different_count = sum(
        1
        for pair in combined
        if pair["label"] == 0
    )

    print(
        f"Total training pairs : "
        f"{len(combined)}"
    )

    print(
        f"SAME                 : "
        f"{same_count}"
    )

    print(
        f"DIFFERENT            : "
        f"{different_count}"
    )

    return combined


def prepare_batch(pairs, encode):
    input_a = []
    input_b = []
    labels = []

    for pair in pairs:
        input_a.append(
            encode(pair["text_a"])
        )

        input_b.append(
            encode(pair["text_b"])
        )

        labels.append(
            float(pair["label"])
        )

    input_a = torch.tensor(
        input_a,
        dtype=torch.long,
        device=DEVICE,
    )

    input_b = torch.tensor(
        input_b,
        dtype=torch.long,
        device=DEVICE,
    )

    labels = torch.tensor(
        labels,
        dtype=torch.float32,
        device=DEVICE,
    )

    return input_a, input_b, labels


def train():
    print("=" * 60)
    print("V3 TARGETED SEMANTIC TRAINING")
    print("=" * 60)

    vocab = load_vocab()

    token_to_id = vocab["vocabulary"]

    vocab_size = len(token_to_id)

    print(
        f"Vocabulary size      : "
        f"{vocab_size}"
    )

    encode = build_tokenizer(vocab)

    pairs = create_training_pairs()

    input_a, input_b, labels = prepare_batch(
        pairs,
        encode,
    )

    model = SemanticTransformer(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FF_DIM,
        max_sequence_length=MAX_SEQ_LEN,
        dropout=0.1,
    ).to(DEVICE)

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    print()
    print("Training started...")
    print()

    for epoch in range(
        1,
        EPOCHS + 1,
    ):
        model.train()

        optimizer.zero_grad()

        embedding_a = model(input_a)
        embedding_b = model(input_b)

        embedding_a = F.normalize(
            embedding_a,
            p=2,
            dim=1,
        )

        embedding_b = F.normalize(
            embedding_b,
            p=2,
            dim=1,
        )

        similarity = torch.sum(
            embedding_a * embedding_b,
            dim=1,
        )

        target_similarity = (
            labels * 2.0
        ) - 1.0

        loss = F.mse_loss(
            similarity,
            target_similarity,
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        print(
            f"Epoch {epoch:02d}/{EPOCHS} "
            f"- Loss: {loss.item():.6f}"
        )

    print()
    print("Saving V3 model...")

    torch.save(
        model.state_dict(),
        OUTPUT_MODEL,
    )

    with open(
        OUTPUT_VOCAB,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            vocab,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print(
        f"Model saved : "
        f"{OUTPUT_MODEL}"
    )

    print(
        f"Vocab saved : "
        f"{OUTPUT_VOCAB}"
    )

    print()
    print("V3 TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    train()