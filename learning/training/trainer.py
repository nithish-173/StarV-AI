import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.model_config import ModelConfig
from ai_core.model import PersonalAIModel
from learning.training.training_dataset import TrainingDataset

# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "learning"
    / "dataset"
    / "tokenized_data.jsonl"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "ai_core"
    / "personal_ai_model.pt"
)

VOCAB_PATH = (
    PROJECT_ROOT
    / "ai_core"
    / "vocabulary.json"
)


# --------------------------------------------------
# Trainer
# --------------------------------------------------

class Trainer:

    def __init__(self):

        self.device = torch.device("cpu")

        # Load vocabulary
        with open(
            VOCAB_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            vocabulary = json.load(file)

        vocab_size = len(vocabulary)

        # Model configuration
        self.config = ModelConfig(
            vocab_size=vocab_size,
            context_length=256,
            embedding_size=256,
            num_layers=4,
            num_heads=4,
            dropout=0.1
        )

        # Create model
        self.model = PersonalAIModel(
            self.config
        ).to(self.device)

        # Dataset
        self.dataset = TrainingDataset(
            PROJECT_ROOT / "learning" / "dataset" / "tokenized_data_candidate_v1.jsonl"
        )

        self.loader = DataLoader(
            self.dataset,
            batch_size=1,
            shuffle=True
        )

        # Loss
        self.criterion = nn.CrossEntropyLoss()

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=0.0005
        )

        self.start_epoch = 0

        self.load_checkpoint()


    # --------------------------------------------------
    # Load previous checkpoint
    # --------------------------------------------------

    def load_checkpoint(self):

        if MODEL_PATH.exists():

            print(
                "Loading previous AI knowledge..."
            )

            checkpoint = torch.load(
                MODEL_PATH,
                map_location=self.device,
                weights_only=False
            )

            self.model.load_state_dict(
                checkpoint["model_state"]
            )

            self.optimizer.load_state_dict(
                checkpoint["optimizer_state"]
            )

            self.start_epoch = (
                checkpoint["epoch"] + 1
            )

            print(
                f"Resuming training from "
                f"epoch {self.start_epoch}"
            )

        else:

            print(
                "No previous checkpoint found."
            )

            print(
                "Starting new AI model."
            )


    # --------------------------------------------------
    # Train
    # --------------------------------------------------

    def train(self, epochs=3):

        self.model.train()

        for epoch in range(
            self.start_epoch,
            self.start_epoch + epochs
        ):

            total_loss = 0.0

            for input_ids, target_ids in self.loader:

                input_ids = input_ids.to(
                    self.device
                )

                target_ids = target_ids.to(
                    self.device
                )

                self.optimizer.zero_grad()

                output = self.model(
                    input_ids
                )

                loss = self.criterion(
                    output.reshape(
                        -1,
                        output.size(-1)
                    ),
                    target_ids.reshape(-1)
                )

                loss.backward()

                self.optimizer.step()

                total_loss += loss.item()

            average_loss = (
                total_loss / len(self.loader)
            )

            print(
                f"Epoch {epoch + 1} | "
                f"Loss: {average_loss:.4f}"
            )

            self.save_checkpoint(epoch + 1)


    # --------------------------------------------------
    # Save checkpoint
    # --------------------------------------------------

    def save_checkpoint(self, epoch):

        checkpoint = {
            "epoch": epoch,
            "model_state":
                self.model.state_dict(),
            "optimizer_state":
                self.optimizer.state_dict()
        }

        candidate_path = PROJECT_ROOT / "ai_core" / "personal_ai_model_candidate.pt"

        if candidate_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing candidate checkpoint: {candidate_path}"
            )

        torch.save(
            checkpoint,
            candidate_path
        )

        print(
            "AI checkpoint saved."
        )


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    trainer = Trainer()

    trainer.train(
        epochs=3
    )

    print(
        "Training completed."
    )