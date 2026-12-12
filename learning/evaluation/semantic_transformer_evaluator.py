from pathlib import Path

import torch
import torch.nn.functional as F

from ai_core.semantic_transformer import SemanticTransformer
from learning.dataset.semantic_dataset import SemanticDataset
from learning.dataset.semantic_tokenizer_v2 import SemanticTokenizerV2


class SemanticTransformerEvaluator:

    def __init__(self):

        self.device = torch.device("cpu")

        self.root = Path(__file__).parents[2]

        self.model_file = (
            self.root
            / "ai_core"
            / "semantic_transformer.pt"
        )

        self.vocabulary_file = (
            self.root
            / "ai_core"
            / "semantic_transformer_vocabulary.json"
        )

        self.dataset = SemanticDataset()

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

        score = F.cosine_similarity(
            vector_a,
            vector_b,
            dim=1
        )

        return score.item()

    def evaluate(self):

        print("================================")
        print("SEMANTIC TRANSFORMER EVALUATION")
        print("================================")

        pairs = self.dataset.get_training_data()

        print("\nDataset size:", len(pairs))

        correct = 0
        same_count = 0
        different_count = 0

        threshold = 0.50

        for index, pair in enumerate(pairs, start=1):

            score = self.similarity(
                pair["text_a"],
                pair["text_b"]
            )

            predicted_same = score >= threshold
            actual_same = pair["label"] == 1

            if predicted_same == actual_same:
                correct += 1

            if actual_same:
                same_count += 1
            else:
                different_count += 1

            prediction = (
                "SAME"
                if predicted_same
                else "DIFFERENT"
            )

            actual = (
                "SAME"
                if actual_same
                else "DIFFERENT"
            )

            status = (
                "PASS"
                if predicted_same == actual_same
                else "FAIL"
            )

            print(
                f"\nPair {index}"
                f"\nText A      : {pair['text_a']}"
                f"\nText B      : {pair['text_b']}"
                f"\nActual      : {actual}"
                f"\nPredicted   : {prediction}"
                f"\nSimilarity  : {score:.4f}"
                f"\nStatus      : {status}"
            )

        accuracy = (
            correct / len(pairs)
            if pairs
            else 0.0
        )

        print("\n================================")
        print("EVALUATION SUMMARY")
        print("================================")

        print("Total pairs :", len(pairs))
        print("Same pairs  :", same_count)
        print("Different   :", different_count)
        print("Correct     :", correct)
        print("Accuracy    :", f"{accuracy * 100:.2f}%")
        print("Threshold   :", threshold)

        print("\n================================")
        print("EVALUATION COMPLETE")
        print("================================")


if __name__ == "__main__":

    evaluator = SemanticTransformerEvaluator()
    evaluator.evaluate()