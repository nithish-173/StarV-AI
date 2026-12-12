import json
from pathlib import Path

import torch
import torch.nn.functional as F

from learning.dataset.semantic_tokenizer_v2 import (
    SemanticTokenizerV2
)

from ai_core.semantic_transformer import (
    SemanticTransformer
)

from learning.evaluation.vocabulary_model_compatibility import (
    VocabularyModelCompatibility
)


DATASET_PATH = (
    "learning/dataset/"
    "unseen_paraphrase_pairs.jsonl"
)

VOCABULARY_PATH = (
    "ai_core/"
    "semantic_vocabulary_rebuilt.json"
)

MODEL_PATH = (
    "ai_core/"
    "semantic_transformer_paraphrase.pt"
)

THRESHOLD = 0.5


# ==========================================================
# LOAD DATASET
# ==========================================================

def load_dataset():

    path = Path(
        DATASET_PATH
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    pairs = []

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            try:
                item = json.loads(line)

            except json.JSONDecodeError as error:

                raise ValueError(
                    f"Invalid JSON at line "
                    f"{line_number}: {error}"
                )

            pairs.append(item)

    return pairs


# ==========================================================
# LOAD MODEL
# ==========================================================

def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu"
    )

    model = SemanticTransformer(
        vocab_size=checkpoint[
            "vocab_size"
        ],
        embedding_dim=checkpoint.get(
            "embedding_dim",
            128
        ),
        max_sequence_length=checkpoint.get(
            "max_sequence_length",
            128
        )
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    return model


# ==========================================================
# EMBEDDING
# ==========================================================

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

        embedding = model.encode(
            input_ids
        )

    return embedding


# ==========================================================
# MAIN
# ==========================================================

def main():

    print(
        "================================"
    )

    print(
        "UNSEEN PARAPHRASE BENCHMARK"
    )

    print(
        "================================"
    )

    # ------------------------------------------------------
    # 1. Compatibility check
    # ------------------------------------------------------

    print(
        "\n[1] Checking vocabulary-model compatibility..."
    )

    compatibility = (
        VocabularyModelCompatibility(
            vocabulary_path=VOCABULARY_PATH,
            model_path=MODEL_PATH
        )
    )

    compatibility_result = (
        compatibility.validate()
    )

    print(
        f"Tokenizer vocabulary: "
        f"{compatibility_result['tokenizer_vocab_size']}"
    )

    print(
        f"Model vocabulary: "
        f"{compatibility_result['model_vocab_size']}"
    )

    if not compatibility_result[
        "compatible"
    ]:

        print(
            "\nCompatibility: FAIL"
        )

        for error in (
            compatibility_result["errors"]
        ):

            print(
                f" - {error}"
            )

        raise SystemExit(
            "Benchmark stopped because "
            "vocabulary and model are incompatible."
        )

    print(
        "Compatibility: PASS"
    )

    # ------------------------------------------------------
    # 2. Load tokenizer
    # ------------------------------------------------------

    print(
        "\n[2] Loading rebuilt vocabulary..."
    )

    tokenizer = (
        SemanticTokenizerV2.load(
            VOCABULARY_PATH
        )
    )

    print(
        f"Tokenizer vocabulary loaded: "
        f"{len(tokenizer)}"
    )

    if len(tokenizer) != (
        compatibility_result[
            "model_vocab_size"
        ]
    ):

        raise SystemExit(
            "Loaded tokenizer size does not "
            "match model vocabulary size."
        )

    # ------------------------------------------------------
    # 3. Load model
    # ------------------------------------------------------

    print(
        "\n[3] Loading semantic model..."
    )

    model = load_model()

    print(
        "Model loaded successfully."
    )

    # ------------------------------------------------------
    # 4. Load unseen dataset
    # ------------------------------------------------------

    print(
        "\n[4] Loading unseen benchmark..."
    )

    pairs = load_dataset()

    print(
        f"Total unseen pairs: {len(pairs)}"
    )

    # ------------------------------------------------------
    # 5. Evaluate
    # ------------------------------------------------------

    print(
        "\n[5] Evaluating..."
    )

    correct = 0
    same_total = 0
    different_total = 0

    for index, pair in enumerate(
        pairs,
        start=1
    ):

        text_a = pair["text_a"]
        text_b = pair["text_b"]
        actual = int(
            pair["label"]
        )

        if actual == 1:
            same_total += 1
        else:
            different_total += 1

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

        similarity = F.cosine_similarity(
            embedding_a,
            embedding_b
        ).item()

        predicted = (
            1
            if similarity >= THRESHOLD
            else 0
        )

        is_correct = (
            predicted == actual
        )

        if is_correct:
            correct += 1

        actual_text = (
            "SAME"
            if actual == 1
            else "DIFFERENT"
        )

        predicted_text = (
            "SAME"
            if predicted == 1
            else "DIFFERENT"
        )

        status = (
            "PASS"
            if is_correct
            else "FAIL"
        )

        print(
            f"\nPair {index}"
        )

        print(
            f"Text A      : {text_a}"
        )

        print(
            f"Text B      : {text_b}"
        )

        print(
            f"Actual      : {actual_text}"
        )

        print(
            f"Predicted   : {predicted_text}"
        )

        print(
            f"Similarity  : {similarity:.4f}"
        )

        print(
            f"Status      : {status}"
        )

    # ------------------------------------------------------
    # 6. Summary
    # ------------------------------------------------------

    total = len(pairs)

    accuracy = (
        correct / total * 100
        if total
        else 0
    )

    print(
        "\n================================"
    )

    print(
        "BENCHMARK SUMMARY"
    )

    print(
        "================================"
    )

    print(
        f"Total pairs : {total}"
    )

    print(
        f"Same pairs  : {same_total}"
    )

    print(
        f"Different   : {different_total}"
    )

    print(
        f"Correct     : {correct}"
    )

    print(
        f"Accuracy    : {accuracy:.2f}%"
    )

    print(
        f"Threshold   : {THRESHOLD}"
    )

    print(
        "\n================================"
    )

    if accuracy >= 80:

        print(
            "UNSEEN PARAPHRASE "
            "GENERALIZATION: PASS"
        )

    else:

        print(
            "UNSEEN PARAPHRASE "
            "GENERALIZATION: NEEDS IMPROVEMENT"
        )

    print(
        "================================"
    )


if __name__ == "__main__":
    main()