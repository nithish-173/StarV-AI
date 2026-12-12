import torch
import torch.nn.functional as F
from pathlib import Path

from ai_core.semantic_encoder import SemanticEncoder
from learning.dataset.semantic_dataset import SemanticDataset


class SemanticEvaluator:

    def __init__(self):

        self.dataset = SemanticDataset()

        self.model_file = (
            Path(__file__).parents[2]
            / "ai_core"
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
    # EVALUATE DATASET
    # =========================================================

    def evaluate(self):

        pairs = self.dataset.get_training_data()

        results = []

        for pair in pairs:

            score = self.similarity(
                pair["text_a"],
                pair["text_b"]
            )

            results.append({
                "text_a": pair["text_a"],
                "text_b": pair["text_b"],
                "label": pair["label"],
                "similarity": score
            })

        return results

    # =========================================================
    # SUMMARY
    # =========================================================

    def summary(self):

        results = self.evaluate()

        similar_scores = [
            item["similarity"]
            for item in results
            if item["label"] == 1
        ]

        different_scores = [
            item["similarity"]
            for item in results
            if item["label"] == 0
        ]

        return {
            "total": len(results),

            "similar_count": len(
                similar_scores
            ),

            "different_count": len(
                different_scores
            ),

            "similar_min": (
                min(similar_scores)
                if similar_scores
                else None
            ),

            "similar_max": (
                max(similar_scores)
                if similar_scores
                else None
            ),

            "different_min": (
                min(different_scores)
                if different_scores
                else None
            ),

            "different_max": (
                max(different_scores)
                if different_scores
                else None
            )
        }


def main():

    print("================================")
    print("SEMANTIC MODEL EVALUATION")
    print("================================")

    evaluator = SemanticEvaluator()

    results = evaluator.evaluate()

    for index, result in enumerate(
        results,
        start=1
    ):

        print(
            f"\nPair {index}"
        )

        print(
            "Label:",
            result["label"]
        )

        print(
            "Similarity:",
            round(
                result["similarity"],
                4
            )
        )

    print("\n================================")
    print("SUMMARY")
    print("================================")

    summary = evaluator.summary()

    for key, value in summary.items():

        print(
            f"{key}: {value}"
        )


if __name__ == "__main__":

    main()