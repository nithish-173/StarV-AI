import sys
import json
from pathlib import Path

# ============================================================
# PROJECT ROOT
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
    / "semantic_pair_transformer_v7_4.pt"
)

VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_4_vocabulary.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

MAX_SEQUENCE_LENGTH = 256

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 256
DROPOUT = 0.1

THRESHOLD = 0.5

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
SEP_ID = 153


# ============================================================
# DIAGNOSTIC BENCHMARK
# ============================================================

BENCHMARK = [

    # --------------------------------------------------------
    # SAME — RELATION PARAPHRASE
    # --------------------------------------------------------

    {
        "id": "same_relation_cpu_01",
        "category": "CPU/Processor",
        "type": "SAME_RELATION",
        "a": "The CPU executes instructions.",
        "b": "The CPU carries out program commands.",
        "label": "SAME",
    },
    {
        "id": "same_relation_cpu_02",
        "category": "CPU/Processor",
        "type": "SAME_RELATION",
        "a": "The processor performs calculations.",
        "b": "The processor handles numerical operations.",
        "label": "SAME",
    },
    {
        "id": "same_relation_display_01",
        "category": "Display/Monitor",
        "type": "SAME_RELATION",
        "a": "The monitor displays visual output.",
        "b": "The monitor presents visual information.",
        "label": "SAME",
    },
    {
        "id": "same_relation_display_02",
        "category": "Display/Monitor",
        "type": "SAME_RELATION",
        "a": "The display shows images.",
        "b": "The display presents pictures.",
        "label": "SAME",
    },
    {
        "id": "same_relation_ram_01",
        "category": "RAM/Memory",
        "type": "SAME_RELATION",
        "a": "RAM stores temporary data.",
        "b": "RAM holds temporary information.",
        "label": "SAME",
    },
    {
        "id": "same_relation_ram_02",
        "category": "RAM/Memory",
        "type": "SAME_RELATION",
        "a": "Memory keeps data available during execution.",
        "b": "Memory maintains information needed by active programs.",
        "label": "SAME",
    },
    {
        "id": "same_relation_keyboard_01",
        "category": "Keyboard/Input",
        "type": "SAME_RELATION",
        "a": "The keyboard accepts user input.",
        "b": "The keyboard receives information from the user.",
        "label": "SAME",
    },
    {
        "id": "same_relation_keyboard_02",
        "category": "Keyboard/Input",
        "type": "SAME_RELATION",
        "a": "Users enter text with a keyboard.",
        "b": "A keyboard allows users to type text.",
        "label": "SAME",
    },
    {
        "id": "same_relation_ssd_01",
        "category": "SSD/Storage",
        "type": "SAME_RELATION",
        "a": "An SSD stores files persistently.",
        "b": "An SSD retains files after shutdown.",
        "label": "SAME",
    },
    {
        "id": "same_relation_ssd_02",
        "category": "SSD/Storage",
        "type": "SAME_RELATION",
        "a": "Solid-state storage keeps files after shutdown.",
        "b": "Solid-state storage preserves stored data without power.",
        "label": "SAME",
    },
    {
        "id": "same_relation_os_01",
        "category": "OS/System Software",
        "type": "SAME_RELATION",
        "a": "The operating system manages hardware.",
        "b": "The operating system controls hardware.",
        "label": "SAME",
    },
    {
        "id": "same_relation_os_02",
        "category": "OS/System Software",
        "type": "SAME_RELATION",
        "a": "System software manages computer resources.",
        "b": "System software coordinates computer resources.",
        "label": "SAME",
    },

    # --------------------------------------------------------
    # SAME — ENTITY + RELATION
    # --------------------------------------------------------

    {
        "id": "same_entity_relation_cpu_01",
        "category": "CPU/Processor",
        "type": "SAME_ENTITY_RELATION",
        "a": "The CPU performs calculations.",
        "b": "The processor handles numerical operations.",
        "label": "SAME",
    },
    {
        "id": "same_entity_relation_display_01",
        "category": "Display/Monitor",
        "type": "SAME_ENTITY_RELATION",
        "a": "The display presents images.",
        "b": "The monitor produces visible output.",
        "label": "SAME",
    },
    {
        "id": "same_entity_relation_ram_01",
        "category": "RAM/Memory",
        "type": "SAME_ENTITY_RELATION",
        "a": "RAM stores temporary data.",
        "b": "Memory keeps information available for active tasks.",
        "label": "SAME",
    },
    {
        "id": "same_entity_relation_keyboard_01",
        "category": "Keyboard/Input",
        "type": "SAME_ENTITY_RELATION",
        "a": "The keyboard accepts user input.",
        "b": "The input device captures information from the user.",
        "label": "SAME",
    },
    {
        "id": "same_entity_relation_ssd_01",
        "category": "SSD/Storage",
        "type": "SAME_ENTITY_RELATION",
        "a": "An SSD stores files.",
        "b": "Solid-state storage preserves files.",
        "label": "SAME",
    },
    {
        "id": "same_entity_relation_os_01",
        "category": "OS/System Software",
        "type": "SAME_ENTITY_RELATION",
        "a": "The operating system manages hardware.",
        "b": "System software coordinates hardware resources.",
        "label": "SAME",
    },

    # --------------------------------------------------------
    # DIFFERENT — SAME CATEGORY / DIFFERENT RELATION
    # --------------------------------------------------------

    {
        "id": "different_relation_cpu_01",
        "category": "CPU/Processor",
        "type": "DIFFERENT_RELATION",
        "a": "The CPU executes instructions.",
        "b": "The CPU stores files persistently.",
        "label": "DIFFERENT",
    },
    {
        "id": "different_relation_display_01",
        "category": "Display/Monitor",
        "type": "DIFFERENT_RELATION",
        "a": "The monitor displays images.",
        "b": "The monitor stores images.",
        "label": "DIFFERENT",
    },
    {
        "id": "different_relation_ram_01",
        "category": "RAM/Memory",
        "type": "DIFFERENT_RELATION",
        "a": "RAM stores temporary data.",
        "b": "RAM permanently stores files.",
        "label": "DIFFERENT",
    },
    {
        "id": "different_relation_keyboard_01",
        "category": "Keyboard/Input",
        "type": "DIFFERENT_RELATION",
        "a": "The keyboard accepts user input.",
        "b": "The keyboard displays visual information.",
        "label": "DIFFERENT",
    },
    {
        "id": "different_relation_ssd_01",
        "category": "SSD/Storage",
        "type": "DIFFERENT_RELATION",
        "a": "An SSD stores files persistently.",
        "b": "An SSD executes program instructions.",
        "label": "DIFFERENT",
    },
    {
        "id": "different_relation_os_01",
        "category": "OS/System Software",
        "type": "DIFFERENT_RELATION",
        "a": "The operating system manages hardware.",
        "b": "The operating system stores user files.",
        "label": "DIFFERENT",
    },

    # --------------------------------------------------------
    # DIFFERENT — CROSS CATEGORY
    # --------------------------------------------------------

    {
        "id": "different_cross_01",
        "category": "Cross Category",
        "type": "DIFFERENT_CROSS_CATEGORY",
        "a": "The CPU performs calculations.",
        "b": "The keyboard accepts user input.",
        "label": "DIFFERENT",
    },
    {
        "id": "different_cross_02",
        "category": "Cross Category",
        "type": "DIFFERENT_CROSS_CATEGORY",
        "a": "The monitor displays visual information.",
        "b": "An SSD stores files persistently.",
        "label": "DIFFERENT",
    },
    {
        "id": "different_cross_03",
        "category": "Cross Category",
        "type": "DIFFERENT_CROSS_CATEGORY",
        "a": "RAM stores temporary data.",
        "b": "The operating system manages hardware.",
        "label": "DIFFERENT",
    },
    {
        "id": "different_cross_04",
        "category": "Cross Category",
        "type": "DIFFERENT_CROSS_CATEGORY",
        "a": "The keyboard receives user input.",
        "b": "The display presents images.",
        "label": "DIFFERENT",
    },
    {
        "id": "different_cross_05",
        "category": "Cross Category",
        "type": "DIFFERENT_CROSS_CATEGORY",
        "a": "System software controls hardware.",
        "b": "RAM stores temporary information.",
        "label": "DIFFERENT",
    },
    {
        "id": "different_cross_06",
        "category": "Cross Category",
        "type": "DIFFERENT_CROSS_CATEGORY",
        "a": "An SSD keeps files after shutdown.",
        "b": "The CPU executes instructions.",
        "label": "DIFFERENT",
    },

    # --------------------------------------------------------
    # DIFFERENT — RELATION CHANGED
    # --------------------------------------------------------

    {
        "id": "relation_change_cpu_01",
        "category": "CPU/Processor",
        "type": "RELATION_CHANGE",
        "a": "The CPU performs calculations.",
        "b": "The CPU stores calculations as files.",
        "label": "DIFFERENT",
    },
    {
        "id": "relation_change_display_01",
        "category": "Display/Monitor",
        "type": "RELATION_CHANGE",
        "a": "The display presents images.",
        "b": "The display stores images.",
        "label": "DIFFERENT",
    },
    {
        "id": "relation_change_ram_01",
        "category": "RAM/Memory",
        "type": "RELATION_CHANGE",
        "a": "RAM stores temporary data.",
        "b": "RAM permanently stores data.",
        "label": "DIFFERENT",
    },
    {
        "id": "relation_change_keyboard_01",
        "category": "Keyboard/Input",
        "type": "RELATION_CHANGE",
        "a": "The keyboard accepts user input.",
        "b": "The keyboard produces visual output.",
        "label": "DIFFERENT",
    },
    {
        "id": "relation_change_ssd_01",
        "category": "SSD/Storage",
        "type": "RELATION_CHANGE",
        "a": "An SSD stores files persistently.",
        "b": "An SSD executes program instructions.",
        "label": "DIFFERENT",
    },
    {
        "id": "relation_change_os_01",
        "category": "OS/System Software",
        "type": "RELATION_CHANGE",
        "a": "The operating system manages hardware.",
        "b": "The operating system displays images.",
        "label": "DIFFERENT",
    },
]


# ============================================================
# TOKENIZER
# ============================================================

class V74PairTokenizer:
    """
    Minimal tokenizer matching the exact V7.4 vocabulary.

    No synonym mapping.
    No external vocabulary.
    No vocabulary modification.
    """

    def __init__(self, token_to_id):
        self.token_to_id = token_to_id

        self.pad_id = token_to_id["<PAD>"]
        self.unk_id = token_to_id["<UNK>"]
        self.bos_id = token_to_id["<BOS>"]
        self.eos_id = token_to_id["<EOS>"]
        self.sep_id = token_to_id["<SEP>"]

    def tokenize(self, text):
        text = text.lower()

        punctuation = {
            ".": " . ",
            ",": " , ",
            "?": " ? ",
            "!": " ! ",
        }

        for old, new in punctuation.items():
            text = text.replace(old, new)

        return text.split()

    def encode_text(self, text):

        tokens = self.tokenize(text)

        ids = [
            self.token_to_id.get(
                token,
                self.unk_id,
            )
            for token in tokens
        ]

        return ids

    def encode_pair(
        self,
        sentence_a,
        sentence_b,
        max_length=256,
    ):

        ids_a = self.encode_text(sentence_a)
        ids_b = self.encode_text(sentence_b)

        token_ids = (
            [self.bos_id]
            + ids_a
            + [self.sep_id]
            + ids_b
            + [self.eos_id]
        )

        segment_ids = (
            [0] * (1 + len(ids_a) + 1)
            + [1] * (len(ids_b) + 1)
        )

        attention_mask = [
            1
        ] * len(token_ids)

        if len(token_ids) > max_length:

            token_ids = token_ids[:max_length]

            segment_ids = segment_ids[:max_length]

            attention_mask = attention_mask[:max_length]

            token_ids[-1] = self.eos_id

        padding_length = (
            max_length - len(token_ids)
        )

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


# ============================================================
# LOAD VOCABULARY
# ============================================================

def load_tokenizer():

    with open(
        VOCABULARY_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        vocabulary = json.load(file)

    token_to_id = vocabulary["token_to_id"]

    vocabulary_size = vocabulary["vocabulary_size"]

    if len(token_to_id) != vocabulary_size:
        raise ValueError(
            "Vocabulary size mismatch: "
            f"declared={vocabulary_size}, "
            f"actual={len(token_to_id)}"
        )

    if token_to_id.get("<SEP>") != SEP_ID:
        raise ValueError(
            "V7.4 <SEP> token ID mismatch."
        )

    tokenizer = V74PairTokenizer(
        token_to_id
    )

    return tokenizer, vocabulary_size


# ============================================================
# LOAD MODEL
# ============================================================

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

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint[
            "model_state_dict"
        ]
    else:
        state_dict = checkpoint

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# PREDICTION
# ============================================================

def predict(
    model,
    tokenizer,
    sentence_a,
    sentence_b,
):

    encoded = tokenizer.encode_pair(
        sentence_a,
        sentence_b,
        MAX_SEQUENCE_LENGTH,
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

        probability = torch.sigmoid(
            logits
        ).item()

    predicted = (
        "SAME"
        if probability >= THRESHOLD
        else "DIFFERENT"
    )

    return predicted, probability


# ============================================================
# METRICS
# ============================================================

def accuracy(records):

    if not records:
        return 0.0

    correct = sum(
        1
        for record in records
        if record["predicted"]
        == record["expected"]
    )

    return (
        correct
        / len(records)
        * 100.0
    )


def print_factor_result(
    records,
    name,
):

    correct = sum(
        1
        for record in records
        if record["predicted"]
        == record["expected"]
    )

    result = (
        correct
        / len(records)
        * 100.0
        if records
        else 0.0
    )

    print(
        f"{name:<35} "
        f"{correct:2d}/{len(records):2d} = "
        f"{result:6.2f}%"
    )


def average(values):

    if not values:
        return 0.0

    return sum(values) / len(values)


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 72)
    print(
        "RELATION vs DIFFERENT DIAGNOSTIC - V7.4"
    )
    print("=" * 72)

    print()
    print("Mode                : Evaluation Only")
    print(
        "Model               : "
        "semantic_pair_transformer_v7_4.pt"
    )
    print("Device              : cpu")
    print(
        f"Diagnostic pairs    : {len(BENCHMARK)}"
    )
    print("Training            : NO")
    print("Checkpoint modified : NO")
    print("Protected benchmark : NOT USED")

    # --------------------------------------------------------
    # VOCABULARY
    # --------------------------------------------------------

    tokenizer, vocab_size = load_tokenizer()

    print()
    print(
        f"Vocabulary size     : {vocab_size}"
    )

    print(
        f"<SEP> token ID      : "
        f"{tokenizer.sep_id}"
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = load_model(
        vocab_size
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"Model parameters    : "
        f"{parameter_count:,}"
    )

    # --------------------------------------------------------
    # INDIVIDUAL RESULTS
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("INDIVIDUAL RESULTS")
    print("=" * 72)

    results = []

    for index, item in enumerate(
        BENCHMARK,
        start=1,
    ):

        predicted, probability = predict(
            model,
            tokenizer,
            item["a"],
            item["b"],
        )

        passed = (
            predicted == item["label"]
        )

        result = {
            **item,
            "expected": item["label"],
            "predicted": predicted,
            "probability": probability,
            "pass": passed,
        }

        results.append(result)

        print()
        print(
            f"[{index:02d}] "
            f"{item['category']} | "
            f"{item['type']}"
        )

        print(
            f"A: {item['a']}"
        )

        print(
            f"B: {item['b']}"
        )

        print(
            f"Expected : {item['label']}"
        )

        print(
            f"Predicted: {predicted} | "
            f"P(SAME)={probability:.4f}"
        )

        print(
            "Result   : "
            f"{'PASS' if passed else 'FAIL'}"
        )

    # --------------------------------------------------------
    # OVERALL
    # --------------------------------------------------------

    correct = sum(
        1
        for result in results
        if result["pass"]
    )

    total = len(results)

    overall = (
        correct
        / total
        * 100.0
        if total
        else 0.0
    )

    print()
    print("=" * 72)
    print("OVERALL RESULT")
    print("=" * 72)

    print(
        f"Total    : {total}"
    )

    print(
        f"Correct  : {correct}"
    )

    print(
        f"Incorrect: {total - correct}"
    )

    print(
        f"Accuracy : {overall:.2f}%"
    )

    # --------------------------------------------------------
    # TYPE ANALYSIS
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("TYPE ANALYSIS")
    print("=" * 72)

    types = [
        "SAME_RELATION",
        "SAME_ENTITY_RELATION",
        "DIFFERENT_RELATION",
        "DIFFERENT_CROSS_CATEGORY",
        "RELATION_CHANGE",
    ]

    for item_type in types:

        records = [
            result
            for result in results
            if result["type"]
            == item_type
        ]

        print_factor_result(
            records,
            item_type,
        )

    # --------------------------------------------------------
    # LABEL ANALYSIS
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("LABEL ANALYSIS")
    print("=" * 72)

    same_records = [
        result
        for result in results
        if result["expected"]
        == "SAME"
    ]

    different_records = [
        result
        for result in results
        if result["expected"]
        == "DIFFERENT"
    ]

    print_factor_result(
        same_records,
        "SAME",
    )

    print_factor_result(
        different_records,
        "DIFFERENT",
    )

    # --------------------------------------------------------
    # CATEGORY ANALYSIS
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("CATEGORY ANALYSIS")
    print("=" * 72)

    categories = [
        "CPU/Processor",
        "Display/Monitor",
        "RAM/Memory",
        "Keyboard/Input",
        "SSD/Storage",
        "OS/System Software",
        "Cross Category",
    ]

    for category in categories:

        records = [
            result
            for result in results
            if result["category"]
            == category
        ]

        if records:

            print_factor_result(
                records,
                category,
            )

    # --------------------------------------------------------
    # CONFIDENCE ANALYSIS
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("CONFIDENCE ANALYSIS")
    print("=" * 72)

    same_correct = [
        result["probability"]
        for result in results
        if result["expected"]
        == "SAME"
        and result["pass"]
    ]

    same_failed = [
        result["probability"]
        for result in results
        if result["expected"]
        == "SAME"
        and not result["pass"]
    ]

    different_correct = [
        result["probability"]
        for result in results
        if result["expected"]
        == "DIFFERENT"
        and result["pass"]
    ]

    different_failed = [
        result["probability"]
        for result in results
        if result["expected"]
        == "DIFFERENT"
        and not result["pass"]
    ]

    print(
        "SAME correct average P(SAME)     : "
        f"{average(same_correct):.4f}"
    )

    print(
        "SAME failed average P(SAME)      : "
        f"{average(same_failed):.4f}"
    )

    print(
        "DIFFERENT correct average P(SAME): "
        f"{average(different_correct):.4f}"
    )

    print(
        "DIFFERENT failed average P(SAME) : "
        f"{average(different_failed):.4f}"
    )

    # --------------------------------------------------------
    # FAILURE SUMMARY
    # --------------------------------------------------------

    failures = [
        result
        for result in results
        if not result["pass"]
    ]

    print()
    print("=" * 72)
    print("FAILURE SUMMARY")
    print("=" * 72)

    if not failures:

        print("No failures.")

    else:

        for result in failures:

            print()

            print(
                f"{result['id']} | "
                f"{result['category']} | "
                f"{result['type']}"
            )

            print(
                f"Expected={result['expected']} "
                f"Predicted={result['predicted']} "
                f"P(SAME)="
                f"{result['probability']:.4f}"
            )

            print(
                f"A: {result['a']}"
            )

            print(
                f"B: {result['b']}"
            )

    # --------------------------------------------------------
    # KEY DIAGNOSTIC
    # --------------------------------------------------------

    same_relation = [
        result
        for result in results
        if result["type"]
        == "SAME_RELATION"
    ]

    different_relation = [
        result
        for result in results
        if result["type"]
        == "DIFFERENT_RELATION"
    ]

    relation_change = [
        result
        for result in results
        if result["type"]
        == "RELATION_CHANGE"
    ]

    print()
    print("=" * 72)
    print("KEY RELATION DIAGNOSTIC")
    print("=" * 72)

    print(
        "SAME relation paraphrase     : "
        f"{accuracy(same_relation):.2f}%"
    )

    print(
        "DIFFERENT same-category      : "
        f"{accuracy(different_relation):.2f}%"
    )

    print(
        "DIFFERENT relation-change    : "
        f"{accuracy(relation_change):.2f}%"
    )

    print()
    print(
        "Interpretation:"
    )

    print(
        "- SAME relation tests whether the model "
        "recognizes different wording for the same relation."
    )

    print(
        "- DIFFERENT same-category tests whether the "
        "model separates different relations involving "
        "the same entity."
    )

    print(
        "- RELATION_CHANGE tests whether changing the "
        "relation changes the semantic classification."
    )

    print()
    print("=" * 72)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 72)

    print(
        "No checkpoint or protected dataset was modified."
    )

    print("=" * 72)


if __name__ == "__main__":
    main()