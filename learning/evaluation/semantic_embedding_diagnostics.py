import json
from pathlib import Path

import torch
import torch.nn.functional as F

from ai_core.semantic_transformer import SemanticTransformer
from learning.dataset.semantic_tokenizer_v2 import SemanticTokenizerV2


VOCAB_FILE = Path("ai_core/semantic_vocabulary_rebuilt.json")

MODEL_FILE = Path(
    "ai_core/semantic_transformer_paraphrase.pt"
)

BENCHMARK_FILE = Path(
    "learning/dataset/unseen_paraphrase_pairs.jsonl"
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_vocabulary(data):
    """
    Supports both:

    {
        "vocabulary": {...}
    }

    and direct vocabulary dictionaries.
    """

    if "vocabulary" in data:
        return data["vocabulary"]

    return data


def load_tokenizer():
    data = load_json(VOCAB_FILE)

    vocabulary = get_vocabulary(data)

    tokenizer = SemanticTokenizerV2(
        vocabulary=vocabulary
    )

    print(
        f"Tokenizer vocabulary: {len(vocabulary)}"
    )

    return tokenizer


def load_model():
    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu"
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    vocab_size = checkpoint.get(
        "vocab_size",
        state_dict["token_embedding.weight"].shape[0]
    )

    embedding_dim = checkpoint.get(
        "embedding_dim",
        state_dict["token_embedding.weight"].shape[1]
    )

    max_sequence_length = checkpoint.get(
        "max_sequence_length",
        128
    )

    model = SemanticTransformer(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        max_sequence_length=max_sequence_length
    )

    model.load_state_dict(state_dict)

    model.eval()

    print(
        f"Model vocabulary: {vocab_size}"
    )

    print(
        f"Embedding dimension: {embedding_dim}"
    )

    print(
        f"Max sequence length: {max_sequence_length}"
    )

    return model


def encode_text(tokenizer, text):
    return tokenizer.encode(text)


def get_embedding(model, tokenizer, text):
    token_ids = encode_text(
        tokenizer,
        text
    )

    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long
    )

    with torch.no_grad():
        embedding = model(input_ids)

    return embedding.squeeze(0)


def cosine_similarity(
    embedding_a,
    embedding_b
):
    return F.cosine_similarity(
        embedding_a.unsqueeze(0),
        embedding_b.unsqueeze(0)
    ).item()


def load_benchmark():
    pairs = []

    with open(
        BENCHMARK_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            pairs.append(
                json.loads(line)
            )

    return pairs


def analyze_pair(
    pair_number,
    pair,
    model,
    tokenizer
):
    text_a = pair["text_a"]
    text_b = pair["text_b"]

    actual = (
        "SAME"
        if pair["label"] == 1
        else "DIFFERENT"
    )

    embedding_a = get_embedding(
        model,
        tokenizer,
        text_a
    )

    embedding_b = get_embedding(
        model,
        tokenizer,
        text_b
    )

    similarity = cosine_similarity(
        embedding_a,
        embedding_b
    )

    print(
        f"\nPair {pair_number}"
    )

    print("-" * 60)

    print(
        f"Text A     : {text_a}"
    )

    print(
        f"Text B     : {text_b}"
    )

    print(
        f"Actual     : {actual}"
    )

    print(
        f"Similarity : {similarity:.4f}"
    )

    print(
        f"Embedding A norm : "
        f"{embedding_a.norm().item():.4f}"
    )

    print(
        f"Embedding B norm : "
        f"{embedding_b.norm().item():.4f}"
    )

    return (
        similarity,
        embedding_a,
        embedding_b
    )


def main():

    print("=" * 60)

    print(
        "SEMANTIC EMBEDDING DIAGNOSTICS"
    )

    print("=" * 60)

    print(
        "\n[1] Loading tokenizer..."
    )

    tokenizer = load_tokenizer()

    print(
        "\n[2] Loading semantic model..."
    )

    model = load_model()

    print(
        "\n[3] Loading benchmark..."
    )

    pairs = load_benchmark()

    print(
        f"Benchmark pairs: {len(pairs)}"
    )

    print(
        "\n" + "=" * 60
    )

    print(
        "EMBEDDING ANALYSIS"
    )

    print(
        "=" * 60
    )

    all_embeddings = []

    results = []

    for index, pair in enumerate(
        pairs,
        start=1
    ):

        (
            similarity,
            emb_a,
            emb_b
        ) = analyze_pair(
            index,
            pair,
            model,
            tokenizer
        )

        all_embeddings.append(
            emb_a
        )

        all_embeddings.append(
            emb_b
        )

        results.append(
            {
                "pair": index,
                "actual": (
                    "SAME"
                    if pair["label"] == 1
                    else "DIFFERENT"
                ),
                "similarity": similarity
            }
        )

    print(
        "\n" + "=" * 60
    )

    print(
        "STATISTICAL ANALYSIS"
    )

    print(
        "=" * 60
    )

    same_scores = [
        r["similarity"]
        for r in results
        if r["actual"] == "SAME"
    ]

    different_scores = [
        r["similarity"]
        for r in results
        if r["actual"] == "DIFFERENT"
    ]

    same_tensor = torch.tensor(
        same_scores
    )

    different_tensor = torch.tensor(
        different_scores
    )

    print(
        "\nSAME pairs"
    )

    print(
        f"Count : {len(same_scores)}"
    )

    print(
        f"Min   : {same_tensor.min().item():.4f}"
    )

    print(
        f"Max   : {same_tensor.max().item():.4f}"
    )

    print(
        f"Mean  : {same_tensor.mean().item():.4f}"
    )

    print(
        f"Std   : {same_tensor.std().item():.4f}"
    )

    print(
        "\nDIFFERENT pairs"
    )

    print(
        f"Count : {len(different_scores)}"
    )

    print(
        f"Min   : {different_tensor.min().item():.4f}"
    )

    print(
        f"Max   : {different_tensor.max().item():.4f}"
    )

    print(
        f"Mean  : {different_tensor.mean().item():.4f}"
    )

    print(
        f"Std   : {different_tensor.std().item():.4f}"
    )

    print(
        "\n" + "=" * 60
    )

    print(
        "EMBEDDING NORMS"
    )

    print(
        "=" * 60
    )

    embedding_tensor = torch.stack(
        all_embeddings
    )

    norms = torch.norm(
        embedding_tensor,
        dim=1
    )

    print(
        f"Minimum norm : "
        f"{norms.min().item():.4f}"
    )

    print(
        f"Maximum norm : "
        f"{norms.max().item():.4f}"
    )

    print(
        f"Mean norm    : "
        f"{norms.mean().item():.4f}"
    )

    print(
        f"Std norm     : "
        f"{norms.std().item():.4f}"
    )

    print(
        "\n" + "=" * 60
    )

    print(
        "HIGHEST DIFFERENT-PAIR SIMILARITIES"
    )

    print(
        "=" * 60
    )

    different_results = [
        r
        for r in results
        if r["actual"] == "DIFFERENT"
    ]

    different_results.sort(
        key=lambda x: x["similarity"],
        reverse=True
    )

    for result in different_results[:5]:

        print(
            f"Pair {result['pair']} "
            f"→ {result['similarity']:.4f}"
        )

    print(
        "\n" + "=" * 60
    )

    print(
        "LOWEST SAME-PAIR SIMILARITIES"
    )

    print(
        "=" * 60
    )

    same_results = [
        r
        for r in results
        if r["actual"] == "SAME"
    ]

    same_results.sort(
        key=lambda x: x["similarity"]
    )

    for result in same_results[:5]:

        print(
            f"Pair {result['pair']} "
            f"→ {result['similarity']:.4f}"
        )

    print(
        "\n" + "=" * 60
    )

    print(
        "DIAGNOSTIC CONCLUSION"
    )

    print(
        "=" * 60
    )

    if different_tensor.mean().item() > 0.5:

        print(
            "\nWARNING:"
        )

        print(
            "Different concepts have relatively "
            "high average similarity."
        )

    if different_tensor.max().item() > 0.9:

        print(
            "\nWARNING:"
        )

        print(
            "At least one unrelated pair has "
            "extremely high similarity."
        )

    if same_tensor.min().item() < 0.0:

        print(
            "\nWARNING:"
        )

        print(
            "At least one true paraphrase has "
            "negative similarity."
        )

    if norms.std().item() < 0.05:

        print(
            "\nWARNING:"
        )

        print(
            "Embedding norms are highly concentrated."
        )

    print(
        "\nThis diagnostic does NOT modify "
        "the model or training data."
    )

    print(
        "\nUse these statistics to decide "
        "the next model improvement."
    )

    print(
        "\n" + "=" * 60
    )

    print(
        "DIAGNOSTICS COMPLETE"
    )

    print(
        "=" * 60
    )


if __name__ == "__main__":
    main()