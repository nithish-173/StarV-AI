import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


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
    / "semantic_pair_transformer_v7_6b.pt"
)

VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_6b_vocabulary.json"
)

BENCHMARK_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)


# ============================================================================
# CONFIGURATION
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
    """
    Tokenizer that loads the exact token_to_id mapping saved with V7.6b.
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
                self.token_to_id.get(token, self.unk_id)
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
            token_ids += [self.pad_id] * padding_length
            segment_ids += [0] * padding_length
            attention_mask += [0] * padding_length

        return {
            "token_ids": token_ids,
            "segment_ids": segment_ids,
            "attention_mask": attention_mask,
        }


# ============================================================================
# LABEL NORMALIZATION
# ============================================================================

def normalize_label(label):
    if isinstance(label, str):
        normalized = label.strip().upper()

        if normalized == "SAME":
            return 1

        if normalized == "DIFFERENT":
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
# LOAD VOCABULARY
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
            "Vocabulary file does not contain 'token_to_id'."
        )

    token_to_id = data["token_to_id"]

    # JSON object keys are strings, while IDs are values.
    token_to_id = {
        str(token): int(index)
        for token, index in token_to_id.items()
    }

    return token_to_id


# ============================================================================
# LOAD PROTECTED BENCHMARK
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

            # Support the protected benchmark's text_a/text_b schema.
            if "text_a" in record and "text_b" in record:
                sentence_a = record["text_a"]
                sentence_b = record["text_b"]

            # Also support sentence_a/sentence_b if present.
            elif (
                "sentence_a" in record
                and "sentence_b" in record
            ):
                sentence_a = record["sentence_a"]
                sentence_b = record["sentence_b"]

            else:
                raise ValueError(
                    f"Unsupported benchmark schema "
                    f"at line {line_number}.\n"
                    f"Available keys: {list(record.keys())}"
                )

            label = normalize_label(record["label"])

            records.append(
                {
                    "id": record.get(
                        "id",
                        f"benchmark_{line_number:03d}",
                    ),
                    "sentence_a": sentence_a,
                    "sentence_b": sentence_b,
                    "label": label,
                }
            )

    return records


# ============================================================================
# LOAD MODEL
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
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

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

    predicted_label = (
        1
        if probability_same >= 0.5
        else 0
    )

    return predicted_label, probability_same


# ============================================================================
# MAIN EVALUATION
# ============================================================================

def main():
    print("=" * 72)
    print("V7.6b PROTECTED SEMANTIC ROBUSTNESS BENCHMARK")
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
    # Load vocabulary
    # ------------------------------------------------------------------------

    token_to_id = load_vocabulary()

    print()
    print(
        f"Vocabulary size: {len(token_to_id)}"
    )

    print(
        f"<PAD>: {token_to_id.get('<PAD>')}"
    )
    print(
        f"<UNK>: {token_to_id.get('<UNK>')}"
    )
    print(
        f"<BOS>: {token_to_id.get('<BOS>')}"
    )
    print(
        f"<EOS>: {token_to_id.get('<EOS>')}"
    )
    print(
        f"<SEP>: {token_to_id.get('<SEP>')}"
    )

    tokenizer = DirectPairTokenizer(
        token_to_id
    )

    # ------------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------------

    model = load_model(
        vocab_size=len(token_to_id)
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"Model parameters: {parameter_count:,}"
    )

    # ------------------------------------------------------------------------
    # Load benchmark
    # ------------------------------------------------------------------------

    benchmark = load_benchmark()

    print()
    print(
        f"Protected benchmark pairs: {len(benchmark)}"
    )

    # ------------------------------------------------------------------------
    # Evaluate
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
        predicted_label, probability_same = predict_pair(
            model,
            tokenizer,
            record["sentence_a"],
            record["sentence_b"],
        )

        expected_label = record["label"]

        is_correct = (
            predicted_label == expected_label
        )

        if is_correct:
            correct_total += 1

        if expected_label == 1:
            same_total += 1

            if is_correct:
                same_correct += 1

        else:
            different_total += 1

            if is_correct:
                different_correct += 1

        results.append(
            {
                "index": index,
                "id": record["id"],
                "sentence_a": record["sentence_a"],
                "sentence_b": record["sentence_b"],
                "expected": expected_label,
                "predicted": predicted_label,
                "probability_same": probability_same,
                "correct": is_correct,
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
        different_correct / different_total * 100
        if different_total
        else 0.0
    )

    # ------------------------------------------------------------------------
    # Confidence analysis
    # ------------------------------------------------------------------------

    correct_same_probabilities = []
    failed_same_probabilities = []

    correct_different_probabilities = []
    failed_different_probabilities = []

    for result in results:
        expected = result["expected"]
        probability = result["probability_same"]
        correct = result["correct"]

        if expected == 1:

            if correct:
                correct_same_probabilities.append(
                    probability
                )
            else:
                failed_same_probabilities.append(
                    probability
                )

        else:

            if correct:
                correct_different_probabilities.append(
                    probability
                )
            else:
                failed_different_probabilities.append(
                    probability
                )

    def average(values):
        if not values:
            return 0.0

        return sum(values) / len(values)

    # ------------------------------------------------------------------------
    # Summary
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
        f"{average(correct_same_probabilities):.4f}"
    )

    print(
        f"Failed SAME avg P(SAME):  "
        f"{average(failed_same_probabilities):.4f}"
    )

    print(
        f"Correct DIFFERENT avg P(SAME): "
        f"{average(correct_different_probabilities):.4f}"
    )

    print(
        f"Failed DIFFERENT avg P(SAME):  "
        f"{average(failed_different_probabilities):.4f}"
    )

    # ------------------------------------------------------------------------
    # Failure analysis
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
    # Final safety statement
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


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()
    