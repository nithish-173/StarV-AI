from pathlib import Path
import json

import torch
import torch.nn.functional as F

from ai_core.semantic_transformer import SemanticTransformer
from learning.dataset.semantic_dataset import SemanticDataset
from learning.dataset.semantic_tokenizer_v2 import SemanticTokenizerV2


class ParaphraseTransformerEvaluator:

    def __init__(self):

        self.device = torch.device("cpu")
        self.root = Path(__file__).parents[2]

        self.model_file = (
            self.root
            / "ai_core"
            / "semantic_transformer_paraphrase.pt"
        )

        self.vocabulary_file = (
            self.root
            / "ai_core"
            / "semantic_transformer_paraphrase_vocabulary.json"
        )

        self.semantic_dataset = SemanticDataset()

        self.tokenizer = SemanticTokenizerV2.load(
            self.vocabulary_file
        )

        self.paraphrase_file = (
            self.root
            / "learning"
            / "dataset"
            / "paraphrase_pairs.jsonl"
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

    def load_paraphrase_data(self):

        pairs = []

        if not self.paraphrase_file.exists():
            return pairs

        with open(
            self.paraphrase_file,
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                line = line.strip()

                if not line:
                    continue

                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if not {
                    "text_a",
                    "text_b",
                    "label"
                }.issubset(item):
                    continue

                pairs.append(item)

        return pairs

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

    def evaluate(self):

        print("================================")
        print("PARAPHRASE TRANSFORMER EVALUATION")
        print("================================")

        semantic_pairs = (
            self.semantic_dataset.get_training_data()
        )

        paraphrase_pairs = (
            self.load_paraphrase_data()
        )

        pairs = semantic_pairs + paraphrase_pairs

        threshold = 0.50

        correct = 0
        same_count = 0
        different_count = 0

        for index, pair in enumerate(
            pairs,
            start=1
        ):

            score = self.similarity(
                pair["text_a"],
                pair["text_b"]
            )

            actual_same = pair["label"] == 1
            predicted_same = score >= threshold

            if actual_same:
                same_count += 1
            else:
                different_count += 1

            if predicted_same == actual_same:
                correct += 1
                status = "PASS"
            else:
                status = "FAIL"

            actual = (
                "SAME"
                if actual_same
                else "DIFFERENT"
            )

            predicted = (
                "SAME"
                if predicted_same
                else "DIFFERENT"
            )

            print(f"\nPair {index}")
            print("Text A      :", pair["text_a"])
            print("Text B      :", pair["text_b"])
            print("Actual      :", actual)
            print("Predicted   :", predicted)
            print("Similarity  :", f"{score:.4f}")
            print("Status      :", status)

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
        print("PARAPHRASE EVALUATION COMPLETE")
        print("================================")


if __name__ == "__main__":

    evaluator = ParaphraseTransformerEvaluator()
    evaluator.evaluate()