import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# ---------------------------------------------------------
# Project root
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------
# Imports
# ---------------------------------------------------------

from ai_core.semantic_pair_transformer_v7 import SemanticPairTransformerV7
from learning.dataset.semantic_pair_tokenizer_v7 import SemanticPairTokenizerV7

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

MODEL_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_2.pt"
)

VOCABULARY_FILE = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_2_vocabulary.json"
)

BENCHMARK_FILE = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "semantic_robustness_v7.jsonl"
)

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

DEVICE = torch.device("cpu")

# ---------------------------------------------------------
# Load vocabulary
# ---------------------------------------------------------

with open(
    VOCABULARY_FILE,
    "r",
    encoding="utf-8"
) as f:

    vocabulary_data = json.load(f)

if isinstance(vocabulary_data, dict):

    if "vocabulary" in vocabulary_data:
        vocabulary = vocabulary_data["vocabulary"]

    elif "token_to_id" in vocabulary_data:
        vocabulary = vocabulary_data["token_to_id"]

    else:
        vocabulary = vocabulary_data

else:
    raise ValueError(
        "Unsupported vocabulary file format."
    )

vocabulary = {
    token: int(token_id)
    for token, token_id in vocabulary.items()
}

# ---------------------------------------------------------
# Load tokenizer
# ---------------------------------------------------------

tokenizer = SemanticPairTokenizerV7()

tokenizer.token_to_id = vocabulary

tokenizer.id_to_token = {
    token_id: token
    for token, token_id in vocabulary.items()
}

# ---------------------------------------------------------
# Load model
# ---------------------------------------------------------

model = SemanticPairTransformerV7(
    vocab_size=len(vocabulary)
)

checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE
)

if (
    isinstance(checkpoint, dict)
    and "model_state_dict" in checkpoint
):

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(
        checkpoint
    )

model.to(DEVICE)
model.eval()

# ---------------------------------------------------------
# Representation extraction
# ---------------------------------------------------------

def get_sentence_representation(
    text
):
    """
    Encode one sentence as a self-pair:

        Sentence + <SEP> + Sentence

    This is used only as a diagnostic representation.

    It does NOT affect model weights or predictions.
    """

    encoded = tokenizer.encode_pair(
        text,
        text
    )

    input_ids = torch.tensor(
        [encoded["token_ids"]],
        dtype=torch.long,
        device=DEVICE
    )

    segment_ids = torch.tensor(
        [encoded["segment_ids"]],
        dtype=torch.long,
        device=DEVICE
    )

    attention_mask = torch.tensor(
        [encoded["attention_mask"]],
        dtype=torch.long,
        device=DEVICE
    )

    batch_size, sequence_length = input_ids.shape

    position_ids = torch.arange(
        sequence_length,
        device=DEVICE
    ).unsqueeze(0).expand(
        batch_size,
        -1
    )

    with torch.no_grad():

        token_emb = model.token_embedding(
            input_ids
        )

        position_emb = model.position_embedding(
            position_ids
        )

        segment_emb = model.segment_embedding(
            segment_ids
        )

        x = (
            token_emb
            + position_emb
            + segment_emb
        )

        padding_mask = (
            attention_mask == 0
        )

        x = model.encoder(
            x,
            src_key_padding_mask=padding_mask
        )

        x = model.layer_norm(x)

        pooled = x[:, 0, :]

    return pooled.squeeze(0)


# ---------------------------------------------------------
# Load benchmark
# ---------------------------------------------------------

records = []

with open(
    BENCHMARK_FILE,
    "r",
    encoding="utf-8"
) as f:

    for line in f:

        line = line.strip()

        if not line:
            continue

        records.append(
            json.loads(line)
        )

# ---------------------------------------------------------
# Representation analysis
# ---------------------------------------------------------

same_similarities = []
different_similarities = []

same_records = []
different_records = []

for index, record in enumerate(
    records,
    start=1
):

    text_a = record["text_a"]
    text_b = record["text_b"]

    label = int(
        record["label"]
    )

    representation_a = (
        get_sentence_representation(
            text_a
        )
    )

    representation_b = (
        get_sentence_representation(
            text_b
        )
    )

    similarity = F.cosine_similarity(
        representation_a.unsqueeze(0),
        representation_b.unsqueeze(0)
    ).item()

    result = {
        "index": index,
        "label": (
            "SAME"
            if label == 1
            else "DIFFERENT"
        ),
        "similarity": similarity,
        "text_a": text_a,
        "text_b": text_b,
    }

    if label == 1:

        same_similarities.append(
            similarity
        )

        same_records.append(
            result
        )

    else:

        different_similarities.append(
            similarity
        )

        different_records.append(
            result
        )

# ---------------------------------------------------------
# Statistics
# ---------------------------------------------------------

def average(values):

    if not values:
        return 0.0

    return sum(values) / len(values)


same_average = average(
    same_similarities
)

different_average = average(
    different_similarities
)

similarity_gap = (
    same_average
    - different_average
)

# ---------------------------------------------------------
# Report
# ---------------------------------------------------------

print()
print("=" * 70)
print("V7.2 REPRESENTATION ANALYSIS")
print("=" * 70)

print()
print("Diagnostic only.")
print("No model weights were modified.")
print("Protected benchmark was not modified.")

print()
print(
    f"SAME pairs average cosine similarity      : "
    f"{same_average:.4f}"
)

print(
    f"DIFFERENT pairs average cosine similarity : "
    f"{different_average:.4f}"
)

print(
    f"Average similarity gap                   : "
    f"{similarity_gap:.4f}"
)

# ---------------------------------------------------------
# SAME pairs
# ---------------------------------------------------------

print()
print("=" * 70)
print("SAME PAIRS")
print("=" * 70)

for record in same_records:

    print(
        f"{record['index']:02d}. "
        f"Similarity={record['similarity']:.4f}"
    )

    print(
        f"    A: {record['text_a']}"
    )

    print(
        f"    B: {record['text_b']}"
    )

# ---------------------------------------------------------
# DIFFERENT pairs
# ---------------------------------------------------------

print()
print("=" * 70)
print("DIFFERENT PAIRS")
print("=" * 70)

for record in different_records:

    print(
        f"{record['index']:02d}. "
        f"Similarity={record['similarity']:.4f}"
    )

    print(
        f"    A: {record['text_a']}"
    )

    print(
        f"    B: {record['text_b']}"
    )

# ---------------------------------------------------------
# Interpretation
# ---------------------------------------------------------

print()
print("=" * 70)
print("INITIAL INTERPRETATION")
print("=" * 70)

if same_average > different_average:

    print(
        "SAME representations are, on average, "
        "more similar than DIFFERENT representations."
    )

else:

    print(
        "SAME representations are NOT clearly separated "
        "from DIFFERENT representations."
    )

print()
print("=" * 70)