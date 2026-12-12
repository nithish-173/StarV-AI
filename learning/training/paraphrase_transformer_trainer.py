from pathlib import Path
import json

import torch
import torch.nn.functional as F

from ai_core.semantic_transformer import SemanticTransformer
from learning.dataset.semantic_dataset import SemanticDataset
from learning.dataset.semantic_tokenizer_v2 import SemanticTokenizerV2


class ParaphraseTransformerTrainer:

    def __init__(
        self,
        embedding_dim=128,
        num_heads=4,
        num_layers=2,
        feedforward_dim=256,
        max_sequence_length=128,
        learning_rate=0.0005
    ):
        self.device = torch.device("cpu")

        self.root = Path(__file__).parents[2]

        self.semantic_dataset = SemanticDataset()

        self.paraphrase_file = (
            self.root
            / "learning"
            / "dataset"
            / "paraphrase_pairs.jsonl"
        )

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

        self.tokenizer = SemanticTokenizerV2()

        texts = []

        # Original semantic dataset
        for pair in self.semantic_dataset.get_training_data():
            texts.append(pair["text_a"])
            texts.append(pair["text_b"])

        # Paraphrase dataset
        for pair in self.load_paraphrase_data():
            texts.append(pair["text_a"])
            texts.append(pair["text_b"])

        # Build one vocabulary from both datasets.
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

    def load_paraphrase_data(self):

        if not self.paraphrase_file.exists():
            return []

        pairs = []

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

                required = {
                    "text_a",
                    "text_b",
                    "label"
                }

                if not required.issubset(item):
                    continue

                if (
                    not isinstance(item["text_a"], str)
                    or not isinstance(item["text_b"], str)
                ):
                    continue

                if item["label"] not in (0, 1):
                    continue

                pairs.append(item)

        return pairs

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

        return loss.item()

    def train(self, epochs=20):

        semantic_data = (
            self.semantic_dataset.get_training_data()
        )

        paraphrase_data = (
            self.load_paraphrase_data()
        )

        combined_data = (
            semantic_data
            + paraphrase_data
        )

        print("================================")
        print("PARAPHRASE TRANSFORMER TRAINING")
        print("================================")

        print(
            "\nOriginal semantic pairs:",
            len(semantic_data)
        )

        print(
            "Paraphrase pairs:",
            len(paraphrase_data)
        )

        print(
            "Combined pairs:",
            len(combined_data)
        )

        print(
            "Vocabulary size:",
            len(self.tokenizer)
        )

        for epoch in range(epochs):

            total_loss = 0.0

            for pair in combined_data:

                loss = self.train_pair(
                    pair["text_a"],
                    pair["text_b"],
                    pair["label"]
                )

                total_loss += loss

            average_loss = (
                total_loss / len(combined_data)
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
                "max_sequence_length": (
                    self.model.max_sequence_length
                )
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

    trainer = ParaphraseTransformerTrainer()

    trainer.train(epochs=20)