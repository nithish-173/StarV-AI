from pathlib import Path
import torch
import torch.nn.functional as F

from learning.dataset.semantic_tokenizer_v2 import SemanticTokenizerV2
from ai_core.semantic_transformer import SemanticTransformer


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "ai_core"
    / "semantic_transformer_paraphrase.pt"
)

VOCAB_PATH = (
    BASE_DIR
    / "ai_core"
    / "semantic_transformer_paraphrase_vocabulary.json"
)


TEST_PAIRS = [
    (
        "The processor executes instructions.",
        "A printer produces paper documents.",
        "DIFFERENT"
    ),
    (
        "A keyboard receives user input.",
        "A monitor displays visual output.",
        "DIFFERENT"
    ),
    (
        "The CPU executes program commands.",
        "Instructions are carried out by the processor.",
        "SAME"
    ),
    (
        "RAM holds temporary information.",
        "An SSD stores data permanently.",
        "DIFFERENT"
    ),
]


def main():
    print("================================")
    print("SEMANTIC EMBEDDING DEBUG")
    print("================================")
    print()

    tokenizer = SemanticTokenizerV2()
    tokenizer.load(VOCAB_PATH)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu"
    )

    vocab_size = checkpoint["vocab_size"]

    model = SemanticTransformer(
        vocab_size=vocab_size
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(f"Model vocabulary : {vocab_size}")
    print(f"Tokenizer vocab  : {len(tokenizer.vocab)}")
    print()

    for index, (text_a, text_b, expected) in enumerate(
        TEST_PAIRS,
        start=1
    ):
        print("--------------------------------")
        print(f"Test {index}")
        print(f"Expected : {expected}")
        print()

        ids_a = tokenizer.encode(text_a)
        ids_b = tokenizer.encode(text_b)

        print("Text A:")
        print(text_a)
        print("Token IDs:")
        print(ids_a)
        print()

        print("Text B:")
        print(text_b)
        print("Token IDs:")
        print(ids_b)
        print()

        tensor_a = torch.tensor(
            [ids_a],
            dtype=torch.long
        )

        tensor_b = torch.tensor(
            [ids_b],
            dtype=torch.long
        )

        with torch.no_grad():
            embedding_a = model.encode(tensor_a)
            embedding_b = model.encode(tensor_b)

            similarity = F.cosine_similarity(
                embedding_a,
                embedding_b
            ).item()

        print(
            f"Embedding A shape : {tuple(embedding_a.shape)}"
        )

        print(
            f"Embedding B shape : {tuple(embedding_b.shape)}"
        )

        print(
            f"Cosine similarity : {similarity:.6f}"
        )

        print()

    print("================================")
    print("SEMANTIC EMBEDDING DEBUG COMPLETE")
    print("================================")


if __name__ == "__main__":
    main()