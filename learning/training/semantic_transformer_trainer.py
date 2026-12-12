from pathlib import Path

import torch
import torch.nn.functional as F

from ai_core.semantic_transformer import SemanticTransformer
from learning.dataset.semantic_dataset import SemanticDataset
from learning.dataset.semantic_tokenizer_v2 import SemanticTokenizerV2


class SemanticTransformerTrainer:

    def __init__(
        self,
        embedding_dim=128,
        num_heads=4,
        num_layers=2,
        feedforward_dim=256,
        max_sequence_length=128,
        learning_rate=0.001
    ):
        self.device = torch.device("cpu")

        self.dataset = SemanticDataset()

        self.tokenizer = SemanticTokenizerV2()

        # Build vocabulary from all actual dataset sentences.
        texts = []

        for pair in self.dataset.get_training_data():
            texts.append(pair["text_a"])
            texts.append(pair["text_b"])

        self.tokenizer.build_vocabulary(texts)

        self.model = SemanticTransformer(
            vocab_size=len(self.tokenizer),
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            feedforward_dim=feedforward_dim,
            max_sequence_length=max_sequence_length
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

        self.model_file = (
            Path(__file__).parents[2]
            / "ai_core"
            / "semantic_transformer.pt"
        )

        self.vocabulary_file = (
            Path(__file__).parents[2]
            / "ai_core"
            / "semantic_transformer_vocabulary.json"
        )

    def encode_text(self, text):
        token_ids = self.tokenizer.encode(text)

        return torch.tensor(
            token_ids,
            dtype=torch.long,
            device=self.device
        )

    def train_pair(self, text_a, text_b, label):

        self.optimizer.zero_grad()

        ids_a = self.encode_text(text_a)
        ids_b = self.encode_text(text_b)

        vector_a = self.model.encode(ids_a)
        vector_b = self.model.encode(ids_b)

        similarity = F.cosine_similarity(
            vector_a,
            vector_b,
            dim=1
        )

        predicted = (similarity + 1.0) / 2.0

        target = torch.tensor(
            [float(label)],
            dtype=torch.float32,
            device=self.device
        )

        loss = F.mse_loss(
            predicted,
            target
        )

        loss.backward()

        self.optimizer.step()

        return {
            "similarity": similarity.item(),
            "predicted": predicted.item(),
            "loss": loss.item()
        }

    def train(self, epochs=20):

        print("================================")
        print("SEMANTIC TRANSFORMER TRAINING")
        print("================================")

        training_data = self.dataset.get_training_data()

        print("\nDataset size:", len(training_data))
        print("Vocabulary size:", len(self.tokenizer))

        for epoch in range(epochs):

            total_loss = 0.0

            for pair in training_data:

                result = self.train_pair(
                    pair["text_a"],
                    pair["text_b"],
                    pair["label"]
                )

                total_loss += result["loss"]

            average_loss = (
                total_loss / len(training_data)
            )

            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"- Loss: {average_loss:.6f}"
            )

        self.save()

        print("\nTraining complete.")

    def save(self):

        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "vocab_size": len(self.tokenizer),
                "embedding_dim": self.model.embedding_dim,
                "max_sequence_length": self.model.max_sequence_length
            },
            self.model_file
        )

        self.tokenizer.save(
            self.vocabulary_file
        )

        print("\nModel saved:")
        print(self.model_file)

        print("\nVocabulary saved:")
        print(self.vocabulary_file)


if __name__ == "__main__":
    trainer = SemanticTransformerTrainer()
    trainer.train(epochs=20)