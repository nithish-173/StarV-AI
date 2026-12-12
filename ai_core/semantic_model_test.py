import torch
import torch.nn.functional as F
from pathlib import Path

from ai_core.semantic_encoder import SemanticEncoder


class SemanticModelTester:

    def __init__(self):

        self.model_file = (
            Path(__file__).parent
            / "semantic_encoder.pt"
        )

        self.encoder = SemanticEncoder()

        if not self.model_file.exists():

            raise FileNotFoundError(
                f"Model not found: {self.model_file}"
            )

        state_dict = torch.load(
            self.model_file,
            map_location="cpu"
        )

        self.encoder.load_state_dict(
            state_dict
        )

        self.encoder.eval()

    # =========================================================
    # COMPARE
    # =========================================================

    def compare(
        self,
        text_a,
        text_b
    ):

        with torch.no_grad():

            vector_a = self.encoder.encode(
                text_a
            )

            vector_b = self.encoder.encode(
                text_b
            )

            similarity = F.cosine_similarity(
                vector_a.unsqueeze(0),
                vector_b.unsqueeze(0)
            ).item()

        return similarity


def main():

    print("================================")
    print("SEMANTIC MODEL TEST")
    print("================================")

    tester = SemanticModelTester()

    tests = [

        (
            "The processor executes instructions.",
            "The CPU runs instructions."
        ),

        (
            "RAM temporarily stores data.",
            "Memory holds data for active programs."
        ),

        (
            "A keyboard is an input device.",
            "A monitor displays output."
        ),

        (
            "The operating system manages hardware.",
            "The OS controls computer resources."
        )
    ]

    for index, (text_a, text_b) in enumerate(
        tests,
        start=1
    ):

        similarity = tester.compare(
            text_a,
            text_b
        )

        print(
            f"\nTest {index}"
        )

        print(
            "A:",
            text_a
        )

        print(
            "B:",
            text_b
        )

        print(
            "Cosine similarity:",
            round(similarity, 4)
        )


if __name__ == "__main__":

    main()