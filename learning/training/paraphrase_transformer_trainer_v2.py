from pathlib import Path
import json

import torch
import torch.nn.functional as F

from ai_core.semantic_transformer import SemanticTransformer
from learning.dataset.semantic_dataset import SemanticDataset
from learning.dataset.semantic_tokenizer_v2 import SemanticTokenizerV2


class ParaphraseTransformerTrainerV2:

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

        # Rebuilt vocabulary
        self.vocabulary_file = (
            self.root
            / "ai_core"
            / "semantic_vocabulary_rebuilt.json"
        )

        # New model checkpoint
        self.model_file = (
            self.root
            / "ai_core"
            / "semantic_transformer_paraphrase_v2.pt"
        )

        # New tokenizer copy
        self.output_vocabulary_file = (
            self.root
            / "ai_core"
            / "semantic_transformer_paraphrase_v2_vocabulary.json"
        )

        print("================================")
        print("PARAPHRASE TRANSFORMER TRAINER V2")
        print("================================")

        print("\n[1] Loading rebuilt vocabulary...")

        self.tokenizer = self.load_rebuilt_vocabulary()

        print(
            "Vocabulary size:",
            len(self.tokenizer)
        )

        print("\n[2] Loading training datasets...")

        self.paraphrase_data = (
            self.load_paraphrase_data()
        )

        self.semantic_data = (
            self.semantic_dataset.get_training_data()
        )

        self.combined_data = (
            self.semantic_data
            + self.paraphrase_data
        )

        print(
            "Original semantic pairs:",
            len(self.semantic_data)
        )

        print(
            "Paraphrase pairs:",
            len(self.paraphrase_data)
        )

        print(
            "Combined pairs:",
            len(self.combined_data)
        )

        print("\n[3] Creating new model...")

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

        print(
            "Model vocabulary:",
            len(self.tokenizer)
        )

        print(
            "Embedding dimension:",
            embedding_dim
        )

        print(
            "Max sequence length:",
            max_sequence_length
        )

    def load_rebuilt_vocabulary(self):

        if not self.vocabulary_file.exists():
            raise FileNotFoundError(
                f"Rebuilt vocabulary not found:\n"
                f"{self.vocabulary_file}"
            )

        with open(
            self.vocabulary_file,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if "vocabulary" in data:
            vocabulary = data["vocabulary"]
        else:
            vocabulary = data

        tokenizer = SemanticTokenizerV2(
            vocabulary=vocabulary
        )

        return tokenizer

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
                    not isinstance(
                        item["text_a"],
                        str
                    )
                    or not isinstance(
                        item["text_b"],
                        str
                    )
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

    def train_pair(
        self,
        text_a,
        text_b,
        label
    ):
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

        predicted = (
            similarity + 1.0
        ) / 2.0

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

        print("\n================================")
        print("TRAINING START")
        print("================================")

        for epoch in range(epochs):

            total_loss = 0.0

            for pair in self.combined_data:

                loss = self.train_pair(
                    pair["text_a"],
                    pair["text_b"],
                    pair["label"]
                )

                total_loss += loss

            average_loss = (
                total_loss
                / len(self.combined_data)
            )

            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"- Loss: {average_loss:.6f}"
            )

        self.save()

        print(
            "\n================================"
        )

        print(
            "TRAINING COMPLETE"
        )

        print(
            "================================"
        )

    def save(self):

        checkpoint = {
            "model_state_dict":
                self.model.state_dict(),

            "vocab_size":
                len(self.tokenizer),

            "embedding_dim":
                self.model.embedding_dim,

            "max_sequence_length":
                self.model.max_sequence_length
        }

        torch.save(
            checkpoint,
            self.model_file
        )

        self.tokenizer.save(
            self.output_vocabulary_file
        )

        print("\nNew model saved:")

        print(
            self.model_file
        )

        print("\nNew vocabulary saved:")

        print(
            self.output_vocabulary_file
        )


if __name__ == "__main__":

    trainer = (
        ParaphraseTransformerTrainerV2()
    )

    trainer.train(
        epochs=20
    )