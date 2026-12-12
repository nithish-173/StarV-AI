import sys
import json
from pathlib import Path

# ============================================================
# PROJECT ROOT / IMPORT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import torch

from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7


# ============================================================
# PATHS
# ============================================================

CHECKPOINT_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_6.pt"
)

VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_6_vocabulary.json"
)

PROTECTED_BENCHMARK_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 256
DROPOUT = 0.1


# ============================================================
# DIRECT VOCABULARY TOKENIZER
# ============================================================

class DirectPairTokenizer:
    """
    Uses the exact token_to_id mapping stored in the
    V7.6 vocabulary file.

    No vocabulary modification.
    No token remapping.
    """

    def __init__(self, token_to_id):
        self.token_to_id = token_to_id

        self.pad_id = token_to_id["<PAD>"]
        self.unk_id = token_to_id["<UNK>"]
        self.bos_id = token_to_id["<BOS>"]
        self.eos_id = token_to_id["<EOS>"]
        self.sep_id = token_to_id["<SEP>"]

    def tokenize(self, text):
        return text.lower().strip().split()

    def encode_tokens(self, text):
        tokens = self.tokenize(text)

        return [
            self.token_to_id.get(
                token,
                self.unk_id
            )
            for token in tokens
        ]

    def encode_pair(
        self,
        sentence_a,
        sentence_b,
        max_length=256,
    ):
        tokens_a = self.encode_tokens(sentence_a)
        tokens_b = self.encode_tokens(sentence_b)

        token_ids = (
            [self.bos_id]
            + tokens_a
            + [self.sep_id]
            + tokens_b
            + [self.eos_id]
        )

        segment_ids = (
            [0] * (1 + len(tokens_a) + 1)
            + [1] * (len(tokens_b) + 1)
        )

        attention_mask = [1] * len(token_ids)

        if len(token_ids) > max_length:
            token_ids = token_ids[:max_length]
            segment_ids = segment_ids[:max_length]
            attention_mask = attention_mask[:max_length]

        padding_length = max_length - len(token_ids)

        if padding_length > 0:
            token_ids.extend(
                [self.pad_id] * padding_length
            )

            segment_ids.extend(
                [0] * padding_length
            )

            attention_mask.extend(
                [0] * padding_length
            )

        return {
            "token_ids": token_ids,
            "segment_ids": segment_ids,
            "attention_mask": attention_mask,
        }


# ============================================================
# LOAD VOCABULARY
# ============================================================

def load_vocabulary():
    with open(
        VOCABULARY_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


# ============================================================
# LOAD PROTECTED BENCHMARK
# ============================================================

def load_benchmark():
    records = []

    with open(
        PROTECTED_BENCHMARK_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:
            line = line.strip()

            if not line:
                continue

            record = json.loads(line)

            # ------------------------------------------------
            # Support the actual protected benchmark schema.
            # Older datasets use text_a/text_b.
            # Newer datasets may use sentence_a/sentence_b.
            # ------------------------------------------------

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
                    "Unsupported protected benchmark "
                    "record format.\n"
                    f"Available keys: "
                    f"{list(record.keys())}"
                )

            label = record["label"]

            if isinstance(label, str):
                label = label.strip().upper()

            elif isinstance(label, (int, float)):
                label = (
                    "SAME"
                    if int(label) == 1
                    else "DIFFERENT"
                )

            if label not in {
                "SAME",
                "DIFFERENT",
            }:
                raise ValueError(
                    f"Unsupported label: {label}"
                )

            records.append(
                {
                    "sentence_a": sentence_a,
                    "sentence_b": sentence_b,
                    "label": label,
                }
            )

    return records


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(vocabulary_size):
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

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=DEVICE,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )
    else:
        model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# PREDICTION
# ============================================================

def predict_pair(
    model,
    tokenizer,
    sentence_a,
    sentence_b,
):
    encoded = tokenizer.encode_pair(
        sentence_a,
        sentence_b,
        max_length=MAX_SEQUENCE_LENGTH,
    )

    token_ids = torch.tensor(
        encoded["token_ids"],
        dtype=torch.long,
        device=DEVICE,
    ).unsqueeze(0)

    segment_ids = torch.tensor(
        encoded["segment_ids"],
        dtype=torch.long,
        device=DEVICE,
    ).unsqueeze(0)

    attention_mask = torch.tensor(
        encoded["attention_mask"],
        dtype=torch.long,
        device=DEVICE,
    ).unsqueeze(0)

    with torch.no_grad():
        logit = model(
            token_ids,
            segment_ids,
            attention_mask,
        )

        probability_same = torch.sigmoid(
            logit
        ).item()

    predicted_label = (
        "SAME"
        if probability_same >= 0.5
        else "DIFFERENT"
    )

    return predicted_label, probability_same


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print("Semantic Robustness Benchmark - V7.6")
    print("=" * 72)

    print()
    print("Checkpoint:")
    print(CHECKPOINT_FILE)

    print()
    print("Vocabulary:")
    print(VOCABULARY_FILE)

    print()
    print("Protected benchmark:")
    print(PROTECTED_BENCHMARK_FILE)

    print()
    print("Training: NO")
    print("Checkpoint modified: NO")
    print("Benchmark modified: NO")

    vocabulary = load_vocabulary()

    vocabulary_size = vocabulary["vocabulary_size"]

    token_to_id = vocabulary["token_to_id"]

    print()
    print(
        f"Vocabulary size: {vocabulary_size}"
    )

    print(
        f"<SEP>: "
        f"{token_to_id['<SEP>']}"
    )

    model = load_model(vocabulary_size)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"Model parameters: "
        f"{parameter_count:,}"
    )

    tokenizer = DirectPairTokenizer(
        token_to_id
    )

    benchmark = load_benchmark()

    print()
    print(
        f"Benchmark records: "
        f"{len(benchmark)}"
    )

    correct_total = 0

    same_total = 0
    same_correct = 0

    different_total = 0
    different_correct = 0

    failed_cases = []

    correct_same_probabilities = []
    failed_same_probabilities = []

    correct_different_probabilities = []
    failed_different_probabilities = []

    print()

    for index, record in enumerate(
        benchmark,
        start=1,
    ):

        sentence_a = record["sentence_a"]
        sentence_b = record["sentence_b"]
        expected = record["label"]

        predicted, probability_same = predict_pair(
            model,
            tokenizer,
            sentence_a,
            sentence_b,
        )

        passed = predicted == expected

        if passed:
            correct_total += 1

        if expected == "SAME":

            same_total += 1

            if passed:
                same_correct += 1

                correct_same_probabilities.append(
                    probability_same
                )

            else:
                failed_same_probabilities.append(
                    probability_same
                )

        elif expected == "DIFFERENT":

            different_total += 1

            if passed:
                different_correct += 1

                correct_different_probabilities.append(
                    probability_same
                )

            else:
                failed_different_probabilities.append(
                    probability_same
                )

        if not passed:

            failed_cases.append(
                {
                    "index": index,
                    "expected": expected,
                    "predicted": predicted,
                    "probability_same": probability_same,
                    "sentence_a": sentence_a,
                    "sentence_b": sentence_b,
                }
            )

        status = (
            "PASS"
            if passed
            else "FAIL"
        )

        print(
            f"[{index:02d}] {status}"
        )

        print(
            f"Expected: {expected}"
        )

        print(
            f"Predicted: {predicted}"
        )

        print(
            f"P(SAME): "
            f"{probability_same:.4f}"
        )

        print(
            f"A: {sentence_a}"
        )

        print(
            f"B: {sentence_b}"
        )

        print()

    # ========================================================
    # RESULTS
    # ========================================================

    overall_accuracy = (
        correct_total / len(benchmark)
        if benchmark
        else 0.0
    )

    same_accuracy = (
        same_correct / same_total
        if same_total
        else 0.0
    )

    different_accuracy = (
        different_correct / different_total
        if different_total
        else 0.0
    )

    def average(values):

        if not values:
            return 0.0

        return sum(values) / len(values)

    print("=" * 72)
    print("V7.6 PROTECTED BENCHMARK RESULTS")
    print("=" * 72)

    print()

    print(
        f"Overall: "
        f"{correct_total}/{len(benchmark)} "
        f"= {overall_accuracy * 100:.2f}%"
    )

    print(
        f"SAME: "
        f"{same_correct}/{same_total} "
        f"= {same_accuracy * 100:.2f}%"
    )

    print(
        f"DIFFERENT: "
        f"{different_correct}/{different_total} "
        f"= {different_accuracy * 100:.2f}%"
    )

    print()

    print("Confidence analysis:")

    print(
        "Correct SAME avg P(SAME): "
        f"{average(correct_same_probabilities):.4f}"
    )

    print(
        "Failed SAME avg P(SAME): "
        f"{average(failed_same_probabilities):.4f}"
    )

    print(
        "Correct DIFFERENT avg P(SAME): "
        f"{average(correct_different_probabilities):.4f}"
    )

    print(
        "Failed DIFFERENT avg P(SAME): "
        f"{average(failed_different_probabilities):.4f}"
    )

    print()

    print(
        f"Failures: "
        f"{len(failed_cases)}"
    )

    if failed_cases:

        print()
        print("Failure details:")

        for failure in failed_cases:

            print()

            print(
                f"[{failure['index']:02d}]"
            )

            print(
                f"Expected: "
                f"{failure['expected']}"
            )

            print(
                f"Predicted: "
                f"{failure['predicted']}"
            )

            print(
                f"P(SAME): "
                f"{failure['probability_same']:.4f}"
            )

            print(
                f"A: "
                f"{failure['sentence_a']}"
            )

            print(
                f"B: "
                f"{failure['sentence_b']}"
            )

    print()
    print("=" * 72)
    print("PROTECTED BENCHMARK COMPLETE")
    print("=" * 72)

    print()
    print("No training performed.")
    print("No checkpoint modification performed.")
    print("Protected benchmark was read-only.")


if __name__ == "__main__":
    main()