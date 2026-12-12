from pathlib import Path

import torch
import torch.nn.functional as F

from ai_core.semantic_transformer import SemanticTransformer
from learning.dataset.semantic_tokenizer_v2 import SemanticTokenizerV2


class TransformerGeneralizationTest:

    def __init__(self):

        self.device = torch.device("cpu")

        root = Path(__file__).parents[1]

        self.model_file = (
            root
            / "ai_core"
            / "semantic_transformer.pt"
        )

        self.vocabulary_file = (
            root
            / "ai_core"
            / "semantic_transformer_vocabulary.json"
        )

        self.tokenizer = SemanticTokenizerV2.load(
            self.vocabulary_file
        )

        checkpoint = torch.load(
            self.model_file,
            map_location=self.device
        )

        self.model = SemanticTransformer(
            vocab_size=checkpoint["vocab_size"],
            embedding_dim=checkpoint["embedding_dim"],
            max_sequence_length=checkpoint[
                "max_sequence_length"
            ]
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

    def encode(self, text):

        token_ids = self.tokenizer.encode(text)

        tensor = torch.tensor(
            token_ids,
            dtype=torch.long,
            device=self.device
        )

        with torch.no_grad():
            return self.model.encode(tensor)

    def similarity(self, text_a, text_b):

        vector_a = self.encode(text_a)
        vector_b = self.encode(text_b)

        return F.cosine_similarity(
            vector_a,
            vector_b,
            dim=1
        ).item()

    def run(self):

        print("================================")
        print("TRANSFORMER GENERALIZATION TEST")
        print("================================")

        test_cases = [

            # Unseen SAME
            (
                "The processor handles program commands.",
                "The CPU processes instructions.",
                1
            ),

            (
                "Computer memory temporarily keeps active data.",
                "RAM holds information while programs are running.",
                1
            ),

            (
                "System software manages computer resources.",
                "The operating system controls system resources.",
                1
            ),

            (
                "The display presents information visually.",
                "A monitor shows visual information.",
                1
            ),

            (
                "A solid state drive permanently stores files.",
                "An SSD provides persistent storage.",
                1
            ),

            # Unseen DIFFERENT
            (
                "A keyboard is used to enter text.",
                "A processor performs calculations.",
                0
            ),

            (
                "RAM temporarily stores active data.",
                "A monitor displays visual output.",
                0
            ),

            (
                "An operating system manages resources.",
                "A hard disk stores files permanently.",
                0
            ),

            (
                "A printer produces physical documents.",
                "The CPU executes instructions.",
                0
            ),

            (
                "An SSD stores information persistently.",
                "A keyboard is an input device.",
                0
            ),
        ]

        threshold = 0.50

        correct = 0

        print("\nTotal unseen pairs:", len(test_cases))

        for index, (text_a, text_b, label) in enumerate(
            test_cases,
            start=1
        ):

            score = self.similarity(
                text_a,
                text_b
            )

            predicted = 1 if score >= threshold else 0

            actual_text = (
                "SAME"
                if label == 1
                else "DIFFERENT"
            )

            predicted_text = (
                "SAME"
                if predicted == 1
                else "DIFFERENT"
            )

            status = (
                "PASS"
                if predicted == label
                else "FAIL"
            )

            if predicted == label:
                correct += 1

            print(f"\nTest {index}")
            print("Text A     :", text_a)
            print("Text B     :", text_b)
            print("Actual     :", actual_text)
            print("Predicted  :", predicted_text)
            print("Similarity :", f"{score:.4f}")
            print("Status     :", status)

        accuracy = correct / len(test_cases)

        print("\n================================")
        print("GENERALIZATION SUMMARY")
        print("================================")

        print(
            "Total tests :",
            len(test_cases)
        )

        print(
            "Correct     :",
            correct
        )

        print(
            "Accuracy    :",
            f"{accuracy * 100:.2f}%"
        )

        print(
            "Threshold   :",
            threshold
        )

        print("\n================================")
        print("GENERALIZATION TEST COMPLETE")
        print("================================")


if __name__ == "__main__":

    test = TransformerGeneralizationTest()
    test.run()