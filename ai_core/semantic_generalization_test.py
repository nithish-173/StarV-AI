import torch
import torch.nn.functional as F
from pathlib import Path

from ai_core.semantic_encoder import SemanticEncoder


class SemanticGeneralizationTester:

    def __init__(self):

        self.model_file = (
            Path(__file__).parent
            / "semantic_encoder.pt"
        )

        if not self.model_file.exists():
            raise FileNotFoundError(
                f"Semantic model not found:\n"
                f"{self.model_file}"
            )

        self.encoder = SemanticEncoder()

        state_dict = torch.load(
            self.model_file,
            map_location="cpu"
        )

        self.encoder.load_state_dict(
            state_dict
        )

        self.encoder.eval()

    # =========================================================
    # SIMILARITY
    # =========================================================

    def similarity(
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

            score = F.cosine_similarity(
                vector_a.unsqueeze(0),
                vector_b.unsqueeze(0)
            ).item()

        return score

    # =========================================================
    # TEST
    # =========================================================

    def run_test(
        self,
        number,
        text_a,
        text_b,
        expected
    ):

        score = self.similarity(
            text_a,
            text_b
        )

        print(
            f"\nTest {number}"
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
            "Expected:",
            expected
        )

        print(
            "Similarity:",
            round(score, 4)
        )


def main():

    print("================================")
    print("SEMANTIC GENERALIZATION TEST")
    print("================================")

    tester = SemanticGeneralizationTester()

    # ---------------------------------------------------------
    # These sentences are intentionally different from the
    # training examples.
    # ---------------------------------------------------------

    tests = [

        (
            1,
            "The CPU is responsible for executing program instructions.",
            "The processor carries out instructions and performs computations.",
            "SIMILAR"
        ),

        (
            2,
            "Computer memory temporarily holds information needed by programs.",
            "RAM keeps data available while applications are running.",
            "SIMILAR"
        ),

        (
            3,
            "A printer produces physical copies of documents.",
            "A keyboard is used to enter information.",
            "DIFFERENT"
        ),

        (
            4,
            "The operating system coordinates hardware resources.",
            "System software manages the computer's hardware.",
            "SIMILAR"
        ),

        (
            5,
            "A display shows visual information to the user.",
            "A processor executes instructions.",
            "DIFFERENT"
        ),

        (
            6,
            "The CPU performs computations for running programs.",
            "The processor executes program instructions.",
            "SIMILAR"
        )
    ]

    for test in tests:

        tester.run_test(
            test[0],
            test[1],
            test[2],
            test[3]
        )


if __name__ == "__main__":

    main()