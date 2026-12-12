import json
from pathlib import Path

import torch
import torch.nn.functional as F

from ai_core.semantic_transformer import SemanticTransformer
from learning.dataset.semantic_tokenizer_v2 import SemanticTokenizerV2


ROOT = Path(__file__).parents[2]

VOCAB_FILE = (
    ROOT
    / "ai_core"
    / "semantic_transformer_paraphrase_v2_vocabulary.json"
)

MODEL_FILE = (
    ROOT
    / "ai_core"
    / "semantic_transformer_paraphrase_v2.pt"
)

BENCHMARK_FILE = (
    ROOT
    / "learning"
    / "dataset"
    / "unseen_paraphrase_pairs.jsonl"
)

THRESHOLD = 0.5


def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def load_tokenizer():

    data = load_json(
        VOCAB_FILE
    )

    if "vocabulary" in data:
        vocabulary = data["vocabulary"]
    else:
        vocabulary = data

    tokenizer = SemanticTokenizerV2(
        vocabulary=vocabulary
    )

    return tokenizer


def load_model():

    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu"
    )

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint[
            "model_state_dict"
        ]

    else:

        state_dict = checkpoint

    vocab_size = checkpoint.get(
        "vocab_size",
        state_dict[
            "token_embedding.weight"
        ].shape[0]
    )

    embedding_dim = checkpoint.get(
        "embedding_dim",
        state_dict[
            "token_embedding.weight"
        ].shape[1]
    )

    max_sequence_length = checkpoint.get(
        "max_sequence_length",
        128
    )

    model = SemanticTransformer(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        num_heads=4,
        num_layers=2,
        feedforward_dim=256,
        max_sequence_length=max_sequence_length
    )

    model.load_state_dict(
        state_dict
    )

    model.eval()

    return model


def load_benchmark():

    pairs = []

    with open(
        BENCHMARK_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            pairs.append(
                json.loads(line)
            )

    return pairs


def get_embedding(
    model,
    tokenizer,
    text
):

    token_ids = tokenizer.encode(
        text
    )

    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long
    )

    with torch.no_grad():

        embedding = model(
            input_ids
        )

    return embedding.squeeze(0)


def calculate_similarity(
    embedding_a,
    embedding_b
):

    return F.cosine_similarity(
        embedding_a.unsqueeze(0),
        embedding_b.unsqueeze(0)
    ).item()


def main():

    print(
        "================================"
    )

    print(
        "V2 UNSEEN PARAPHRASE BENCHMARK"
    )

    print(
        "================================"
    )

    print(
        "\n[1] Loading V2 vocabulary..."
    )

    tokenizer = load_tokenizer()

    print(
        "Tokenizer vocabulary:",
        len(tokenizer)
    )

    print(
        "\n[2] Loading V2 semantic model..."
    )

    model = load_model()

    print(
        "Model loaded successfully."
    )

    print(
        "\n[3] Loading clean unseen benchmark..."
    )

    pairs = load_benchmark()

    print(
        "Total unseen pairs:",
        len(pairs)
    )

    print(
        "\n[4] Evaluating..."
    )

    correct = 0

    same_total = 0
    different_total = 0

    same_correct = 0
    different_correct = 0

    results = []

    for index, pair in enumerate(
        pairs,
        start=1
    ):

        text_a = pair["text_a"]
        text_b = pair["text_b"]

        actual_label = pair["label"]

        actual = (
            "SAME"
            if actual_label == 1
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

        similarity = calculate_similarity(
            embedding_a,
            embedding_b
        )

        predicted_label = (
            1
            if similarity >= THRESHOLD
            else 0
        )

        predicted = (
            "SAME"
            if predicted_label == 1
            else "DIFFERENT"
        )

        is_correct = (
            predicted_label == actual_label
        )

        if is_correct:

            correct += 1
            status = "PASS"

        else:

            status = "FAIL"

        if actual_label == 1:

            same_total += 1

            if is_correct:
                same_correct += 1

        else:

            different_total += 1

            if is_correct:
                different_correct += 1

        results.append(
            {
                "pair": index,
                "actual": actual,
                "predicted": predicted,
                "similarity": similarity,
                "correct": is_correct
            }
        )

        print(
            f"\nPair {index}"
        )

        print(
            "--------------------------------"
        )

        print(
            f"Text A      : {text_a}"
        )

        print(
            f"Text B      : {text_b}"
        )

        print(
            f"Actual      : {actual}"
        )

        print(
            f"Predicted   : {predicted}"
        )

        print(
            f"Similarity  : {similarity:.4f}"
        )

        print(
            f"Status      : {status}"
        )

    total = len(pairs)

    accuracy = (
        correct / total * 100
        if total > 0
        else 0.0
    )

    same_accuracy = (
        same_correct / same_total * 100
        if same_total > 0
        else 0.0
    )

    different_accuracy = (
        different_correct
        / different_total
        * 100
        if different_total > 0
        else 0.0
    )

    print(
        "\n================================"
    )

    print(
        "V2 BENCHMARK SUMMARY"
    )

    print(
        "================================"
    )

    print(
        f"Total pairs      : {total}"
    )

    print(
        f"SAME pairs       : {same_total}"
    )

    print(
        f"DIFFERENT pairs  : {different_total}"
    )

    print(
        f"Correct          : {correct}"
    )

    print(
        f"Incorrect        : {total - correct}"
    )

    print(
        f"Overall accuracy : {accuracy:.2f}%"
    )

    print(
        f"SAME accuracy    : {same_accuracy:.2f}%"
    )

    print(
        f"DIFFERENT accuracy: {different_accuracy:.2f}%"
    )

    print(
        f"Threshold        : {THRESHOLD}"
    )

    print(
        "\n================================"
    )

    if accuracy >= 80.0:

        print(
            "V2 UNSEEN PARAPHRASE "
            "GENERALIZATION: PASS"
        )

    else:

        print(
            "V2 UNSEEN PARAPHRASE "
            "GENERALIZATION: NEEDS IMPROVEMENT"
        )

    print(
        "================================"
    )

    print(
        "\nFailed pairs:"
    )

    failed = [
        result
        for result in results
        if not result["correct"]
    ]

    if not failed:

        print(
            "None"
        )

    else:

        for result in failed:

            print(
                f"Pair {result['pair']} | "
                f"Actual={result['actual']} | "
                f"Predicted={result['predicted']} | "
                f"Similarity={result['similarity']:.4f}"
            )


if __name__ == "__main__":

    main()