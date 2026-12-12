from pathlib import Path

import torch
import torch.nn.functional as F

from ai_core.semantic_transformer import SemanticTransformer
from learning.dataset.semantic_tokenizer_v2 import SemanticTokenizerV2


class UnseenParaphraseTest:

    def __init__(self):

        self.device = torch.device("cpu")

        root = Path(__file__).parents[1]

        self.model_file = (
            root
            / "ai_core"
            / "semantic_transformer_paraphrase.pt"
        )

        self.vocabulary_file = (
            root
            / "ai_core"
            / "semantic_transformer_paraphrase_vocabulary.json"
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
            num_heads=4,
            num_layers=2,
            feedforward_dim=256,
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
        print("UNSEEN PARAPHRASE GENERALIZATION")
        print("================================")

        test_cases = [

            # SAME — unseen paraphrases

            (
                "The CPU executes program commands.",
                "Instructions are carried out by the processor.",
                1
            ),

            (
                "Active applications use temporary memory.",
                "Running programs keep their data in RAM.",
                1
            ),

            (
                "The operating system controls hardware resources.",
                "Computer resources are managed by system software.",
                1
            ),

            (
                "The screen presents visual information.",
                "Users can see information on the display.",
                1
            ),

            (
                "A solid-state drive keeps files permanently.",
                "Persistent data can be stored on an SSD.",
                1
            ),

            (
                "Users provide information through a keyboard.",
                "A keyboard lets people enter data into a computer.",
                1
            ),

            (
                "Printed documents are produced by a printer.",
                "A printer creates physical copies of documents.",
                1
            ),

            (
                "The processor performs mathematical operations.",
                "Computations are handled by the CPU.",
                1
            ),

            # DIFFERENT — unseen unrelated pairs

            (
                "A keyboard accepts user input.",
                "A hard disk stores files.",
                0
            ),

            (
                "RAM holds temporary data.",
                "A printer creates physical documents.",
                0
            ),

            (
                "The CPU processes instructions.",
                "A monitor shows visual information.",
                0
            ),

            (
                "The operating system manages resources.",
                "An SSD stores files permanently.",
                0
            ),

            (
                "A keyboard enters information.",
                "The processor performs calculations.",
                0
            ),

            (
                "A monitor displays output.",
                "RAM temporarily stores active data.",
                0
            ),

            (
                "A printer produces documents.",
                "The operating system manages hardware.",
                0
            ),
        ]

        threshold = 0.50

        correct = 0
        same_total = 0
        different_total = 0

        for index, (text_a, text_b, label) in enumerate(
            test_cases,
            start=1
        ):

            score = self.similarity(
                text_a,
                text_b
            )

            predicted = (
                1
                if score >= threshold
                else 0
            )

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

            if label == 1:
                same_total += 1
            else:
                different_total += 1

            if predicted == label:
                correct += 1
                status = "PASS"
            else:
                status = "FAIL"

            print(f"\nTest {index}")
            print("Text A     :", text_a)
            print("Text B     :", text_b)
            print("Actual     :", actual_text)
            print("Predicted  :", predicted_text)
            print("Similarity :", f"{score:.4f}")
            print("Status     :", status)

        total = len(test_cases)
        accuracy = correct / total

        print("\n================================")
        print("GENERALIZATION SUMMARY")
        print("================================")

        print("Total tests :", total)
        print("Same tests  :", same_total)
        print("Different   :", different_total)
        print("Correct     :", correct)
        print("Accuracy    :", f"{accuracy * 100:.2f}%")
        print("Threshold   :", threshold)

        print("\n================================")
        print("UNSEEN PARAPHRASE TEST COMPLETE")
        print("================================")


if __name__ == "__main__":

    test = UnseenParaphraseTest()
    test.run()