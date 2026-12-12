import torch
import torch.nn.functional as F
from pathlib import Path

from ai_core.semantic_encoder import SemanticEncoder
from learning.dataset.semantic_dataset import SemanticDataset


class SemanticTrainer:

    def __init__(
        self,
        embedding_dim=128,
        hidden_dim=128,
        learning_rate=0.001
    ):

        self.device = torch.device("cpu")

        self.dataset = SemanticDataset()

        self.encoder = SemanticEncoder(
            vocab_size=None,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.encoder.parameters(),
            lr=learning_rate
        )

        self.model_file = (
            Path(__file__).parents[2]
            / "ai_core"
            / "semantic_encoder.pt"
        )

    # =========================================================
    # TRAIN ONE PAIR
    # =========================================================

    def train_pair(
        self,
        text_a,
        text_b,
        label
    ):

        self.optimizer.zero_grad()

        vector_a = self.encoder.encode(
            text_a
        )

        vector_b = self.encoder.encode(
            text_b
        )

        similarity = F.cosine_similarity(
            vector_a.unsqueeze(0),
            vector_b.unsqueeze(0)
        )

        predicted = (
            similarity + 1.0
        ) / 2.0

        # Keep target shape consistent with predicted:
        # predicted -> [1]
        # target    -> [1]

        target = torch.tensor(
            [float(label)],
            dtype=torch.float32
        )

        loss = F.mse_loss(
            predicted,
            target
        )

        loss.backward()

        self.optimizer.step()

        return {
            "loss": loss.item(),
            "similarity": similarity.item(),
            "predicted": predicted.item(),
            "label": label
        }

    # =========================================================
    # TRAIN
    # =========================================================

    def train(self, epochs=10):

        pairs = self.dataset.get_training_data()

        if not pairs:

            print(
                "No semantic training data found."
            )

            return

        print("================================")
        print("SEMANTIC TRAINING")
        print("================================")

        print(
            f"\nTraining pairs: {len(pairs)}"
        )

        print(
            f"Epochs: {epochs}"
        )

        for epoch in range(
            1,
            epochs + 1
        ):

            total_loss = 0.0

            for pair in pairs:

                result = self.train_pair(
                    pair["text_a"],
                    pair["text_b"],
                    pair["label"]
                )

                total_loss += result["loss"]

            average_loss = (
                total_loss / len(pairs)
            )

            print(
                f"Epoch {epoch}/{epochs} "
                f"- Loss: {average_loss:.6f}"
            )

        self.save_model()

    # =========================================================
    # SAVE MODEL
    # =========================================================

    def save_model(self):

        self.model_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        torch.save(
            self.encoder.state_dict(),
            self.model_file
        )

        print(
            "\nModel saved:"
        )

        print(
            self.model_file
        )


if __name__ == "__main__":

    trainer = SemanticTrainer()

    trainer.train(
        epochs=10
    )