import json
import sys
from pathlib import Path

import torch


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

CHECKPOINT_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_7.pt"
)

VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_7_vocabulary.json"
)

BENCHMARK_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)


# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

DEVICE = torch.device("cpu")

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
MAX_SEQUENCE_LENGTH = 256
DROPOUT = 0.1


# ============================================================================
# DIRECT TOKENIZER
# ============================================================================

class DirectPairTokenizer:

    def __init__(self, token_to_id):
        self.token_to_id = token_to_id

        self.pad_id = token_to_id["<PAD>"]
        self.unk_id = token_to_id["<UNK>"]
        self.bos_id = token_to_id["<BOS>"]
        self.eos_id = token_to_id["<EOS>"]
        self.sep_id = token_to_id["<SEP>"]

    def encode_text(self, text):
        tokens = text.strip().split()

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

        padding = max_length - len(token_ids)

        if padding > 0:
            token_ids += [self.pad_id] * padding
            segment_ids += [0] * padding
            attention_mask += [0] * padding

        return {
            "token_ids": token_ids,
            "segment_ids": segment_ids,
            "attention_mask": attention_mask,
        }


# ============================================================================
# LABEL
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

    if isinstance(label, int) and label in (0, 1):
        return label

    if isinstance(label, float) and label in (0.0, 1.0):
        return int(label)

    raise ValueError(
        f"Unsupported label: {label!r}"
    )


# ============================================================================
# VOCABULARY
# ============================================================================

def load_vocabulary():

    with open(
        VOCABULARY_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if "token_to_id" not in data:
        raise KeyError(
            "Vocabulary does not contain token_to_id."
        )

    return {
        str(token): int(index)
        for token, index
        in data["token_to_id"].items()
    }


# ============================================================================
# BENCHMARK
# ============================================================================

def load_benchmark():

    records = []

    with open(
        BENCHMARK_FILE,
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
                    f"Unsupported benchmark schema "
                    f"at line {line_number}."
                )

            records.append(
                {
                    "id": record.get(
                        "id",
                        f"benchmark_{line_number:03d}",
                    ),
                    "sentence_a": sentence_a,
                    "sentence_b": sentence_b,
                    "label": normalize_label(
                        record["label"]
                    ),
                }
            )

    return records


# ============================================================================
# MODEL
# ============================================================================

def load_model(vocab_size):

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

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=DEVICE,
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint[
                "model_state_dict"
            ]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint[
                "state_dict"
            ]

        else:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================================
# PREDICTION
# ============================================================================

def predict(
    model,
    tokenizer,
    sentence_a,
    sentence_b,
):

    encoded = tokenizer.encode_pair(
        sentence_a,
        sentence_b,
    )

    token_ids = torch.tensor(
        [encoded["token_ids"]],
        dtype=torch.long,
        device=DEVICE,
    )

    segment_ids = torch.tensor(
        [encoded["segment_ids"]],
        dtype=torch.long,
        device=DEVICE,
    )

    attention_mask = torch.tensor(
        [encoded["attention_mask"]],
        dtype=torch.long,
        device=DEVICE,
    )

    with torch.no_grad():

        logits = model(
            token_ids,
            segment_ids,
            attention_mask,
        )

        probability_same = torch.sigmoid(
            logits
        ).item()

    predicted = (
        1
        if probability_same >= 0.5
        else 0
    )

    return predicted, probability_same


# ============================================================================
# MAIN
# ============================================================================

def main():

    print("=" * 72)
    print(
        "V7.7 PROTECTED SEMANTIC ROBUSTNESS BENCHMARK"
    )
    print("=" * 72)

    print()
    print(f"Device: {DEVICE}")
    print(
        f"Checkpoint: {CHECKPOINT_FILE.name}"
    )
    print(
        f"Vocabulary: {VOCABULARY_FILE.name}"
    )
    print(
        f"Benchmark: {BENCHMARK_FILE.name}"
    )

    # ------------------------------------------------------------------------
    # Vocabulary
    # ------------------------------------------------------------------------

    token_to_id = load_vocabulary()

    print()
    print(
        f"Vocabulary size: {len(token_to_id)}"
    )

    print(
        f"<PAD>: {token_to_id['<PAD>']}"
    )

    print(
        f"<UNK>: {token_to_id['<UNK>']}"
    )

    print(
        f"<BOS>: {token_to_id['<BOS>']}"
    )

    print(
        f"<EOS>: {token_to_id['<EOS>']}"
    )

    print(
        f"<SEP>: {token_to_id['<SEP>']}"
    )

    tokenizer = DirectPairTokenizer(
        token_to_id
    )

    # ------------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------------

    model = load_model(
        len(token_to_id)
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
    # Protected benchmark
    # ------------------------------------------------------------------------

    benchmark = load_benchmark()

    print()
    print(
        f"Protected benchmark pairs: "
        f"{len(benchmark)}"
    )

    # ------------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------------

    print()
    print("-" * 72)
    print("EVALUATION")
    print("-" * 72)

    results = []

    correct_total = 0

    same_total = 0
    same_correct = 0

    different_total = 0
    different_correct = 0

    for index, record in enumerate(
        benchmark,
        start=1,
    ):

        predicted, probability_same = predict(
            model,
            tokenizer,
            record["sentence_a"],
            record["sentence_b"],
        )

        expected = record["label"]

        correct = (
            predicted == expected
        )

        if correct:
            correct_total += 1

        if expected == 1:

            same_total += 1

            if correct:
                same_correct += 1

        else:

            different_total += 1

            if correct:
                different_correct += 1

        results.append(
            {
                "index": index,
                "id": record["id"],
                "sentence_a": record["sentence_a"],
                "sentence_b": record["sentence_b"],
                "expected": expected,
                "predicted": predicted,
                "probability_same": probability_same,
                "correct": correct,
            }
        )

    # ------------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------------

    total = len(results)

    overall_accuracy = (
        correct_total / total * 100
        if total
        else 0.0
    )

    same_accuracy = (
        same_correct / same_total * 100
        if same_total
        else 0.0
    )

    different_accuracy = (
        different_correct
        / different_total
        * 100
        if different_total
        else 0.0
    )

    # ------------------------------------------------------------------------
    # Confidence
    # ------------------------------------------------------------------------

    correct_same = []
    failed_same = []
    correct_different = []
    failed_different = []

    for result in results:

        probability = result[
            "probability_same"
        ]

        if result["expected"] == 1:

            if result["correct"]:
                correct_same.append(
                    probability
                )
            else:
                failed_same.append(
                    probability
                )

        else:

            if result["correct"]:
                correct_different.append(
                    probability
                )
            else:
                failed_different.append(
                    probability
                )

    def average(values):

        if not values:
            return 0.0

        return sum(values) / len(values)

    # ------------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------------

    print()
    print("=" * 72)
    print("RESULTS")
    print("=" * 72)

    print(
        f"Overall:    "
        f"{correct_total}/{total} "
        f"= {overall_accuracy:.2f}%"
    )

    print(
        f"SAME:       "
        f"{same_correct}/{same_total} "
        f"= {same_accuracy:.2f}%"
    )

    print(
        f"DIFFERENT:  "
        f"{different_correct}/{different_total} "
        f"= {different_accuracy:.2f}%"
    )

    print()
    print("Confidence:")

    print(
        f"Correct SAME avg P(SAME): "
        f"{average(correct_same):.4f}"
    )

    print(
        f"Failed SAME avg P(SAME):  "
        f"{average(failed_same):.4f}"
    )

    print(
        f"Correct DIFFERENT avg P(SAME): "
        f"{average(correct_different):.4f}"
    )

    print(
        f"Failed DIFFERENT avg P(SAME):  "
        f"{average(failed_different):.4f}"
    )

    # ------------------------------------------------------------------------
    # Failures
    # ------------------------------------------------------------------------

    failures = [
        result
        for result in results
        if not result["correct"]
    ]

    print()
    print(
        f"Failures: {len(failures)}"
    )

    if failures:

        print()
        print("-" * 72)
        print("FAILED PAIRS")
        print("-" * 72)

        for result in failures:

            expected_text = (
                "SAME"
                if result["expected"] == 1
                else "DIFFERENT"
            )

            predicted_text = (
                "SAME"
                if result["predicted"] == 1
                else "DIFFERENT"
            )

            print()
            print(
                f"[{result['index']:02d}] "
                f"{result['id']}"
            )

            print(
                f"Expected:  {expected_text}"
            )

            print(
                f"Predicted: {predicted_text}"
            )

            print(
                f"P(SAME):   "
                f"{result['probability_same']:.4f}"
            )

            print(
                f"A: {result['sentence_a']}"
            )

            print(
                f"B: {result['sentence_b']}"
            )

    # ------------------------------------------------------------------------
    # Integrity
    # ------------------------------------------------------------------------

    print()
    print("=" * 72)
    print("EVALUATION COMPLETE")
    print("=" * 72)

    print()
    print("Training performed: NO")
    print("Checkpoint modified: NO")
    print("Protected benchmark modified: NO")
    print("V7.5 checkpoint preserved: YES")
    print("V7.6 checkpoint preserved: YES")
    print("V7.6b checkpoint preserved: YES")
    print("V7.7 checkpoint preserved: YES")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()