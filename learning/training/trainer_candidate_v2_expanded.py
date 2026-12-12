import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.model import PersonalAIModel
from ai_core.model_config import ModelConfig
from learning.training.training_dataset import TrainingDataset


VOCAB_PATH = PROJECT_ROOT / "ai_core" / "vocabulary_candidate_v2.json"
DATASET_PATH = PROJECT_ROOT / "learning" / "dataset" / "tokenized_data_candidate_v4.jsonl"
INITIAL_CHECKPOINT_PATH = PROJECT_ROOT / "ai_core" / "personal_ai_model_candidate_v2_expanded.pt"
OUTPUT_CHECKPOINT_PATH = PROJECT_ROOT / "ai_core" / "personal_ai_model_candidate_v2_trained.pt"

DEVICE = torch.device("cpu")
LEARNING_RATE = 0.0001
BATCH_SIZE = 1
CONTEXT_LENGTH = 256

EXPECTED_SPECIAL_TOKENS = {
    "<PAD>": 0,
    "<UNK>": 1,
    "<BOS>": 2,
    "<EOS>": 3,
}


class CandidateV2ExpandedTrainer:

    def __init__(self):
        self._validate_paths()

        with VOCAB_PATH.open("r", encoding="utf-8") as file:
            self.vocabulary = json.load(file)

        self._validate_vocabulary()

        self.dataset = TrainingDataset(DATASET_PATH)
        self._validate_dataset()

        self.config = ModelConfig(
            vocab_size=len(self.vocabulary),
            context_length=CONTEXT_LENGTH,
            embedding_size=256,
            num_layers=4,
            num_heads=4,
            dropout=0.1,
        )

        self.model = PersonalAIModel(self.config).to(DEVICE)

        self.checkpoint = torch.load(
            INITIAL_CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=False,
        )

        metadata = self.checkpoint.get("metadata", {})

        if metadata.get("experiment") != "vocabulary_expansion_v2":
            raise ValueError("Unexpected parent checkpoint experiment.")

        if metadata.get("training_performed") is not False:
            raise ValueError("Parent checkpoint is not the expected untrained checkpoint.")

        if metadata.get("candidate_vocabulary_size") != len(self.vocabulary):
            raise ValueError("Parent checkpoint vocabulary metadata mismatch.")

        self.model.load_state_dict(
            self.checkpoint["model_state"],
            strict=True,
        )

        self.loader = DataLoader(
            self.dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
        )

        self.criterion = nn.CrossEntropyLoss()

        # New optimizer: resized embedding/output parameters have new shapes.
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=LEARNING_RATE,
        )

        self.record_types = Counter(
            record["type"] for record in self.dataset.records
        )

        self.lesson_ids = sorted({
            record["lesson_id"] for record in self.dataset.records
        })

    def _validate_paths(self):
        for path in (
            VOCAB_PATH,
            DATASET_PATH,
            INITIAL_CHECKPOINT_PATH,
        ):
            if not path.is_file():
                raise FileNotFoundError(path)

        if OUTPUT_CHECKPOINT_PATH.exists():
            raise FileExistsError(
                f"Output checkpoint already exists: {OUTPUT_CHECKPOINT_PATH}"
            )

    def _validate_vocabulary(self):
        if not isinstance(self.vocabulary, dict) or not self.vocabulary:
            raise ValueError("Invalid vocabulary.")

        if any(
            self.vocabulary.get(token) != token_id
            for token, token_id in EXPECTED_SPECIAL_TOKENS.items()
        ):
            raise ValueError("Special token IDs do not match.")

        ids = list(self.vocabulary.values())

        if any(not isinstance(value, int) for value in ids):
            raise ValueError("Vocabulary IDs must be integers.")

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate vocabulary IDs detected.")

        if sorted(ids) != list(range(len(ids))):
            raise ValueError("Vocabulary IDs must be contiguous.")

    def _validate_dataset(self):
        if len(self.dataset) != 130:
            raise ValueError(
                f"Expected 130 records; found {len(self.dataset)}."
            )

        required_lessons = {
            "T0_01", "T0_02", "T0_03", "T0_04",
            "T0_05", "T0_06", "T0_07",
        }

        found_lessons = {
            record.get("lesson_id")
            for record in self.dataset.records
        }

        if found_lessons != required_lessons:
            raise ValueError(
                f"Unexpected lesson distribution: {sorted(found_lessons)}"
            )

        allowed_types = {
            "lesson", "concept", "example", "practice", "assessment"
        }

        for index, record in enumerate(self.dataset.records):
            if record.get("type") not in allowed_types:
                raise ValueError(f"Invalid record type at index {index}.")

            token_ids = record.get("token_ids")

            if not isinstance(token_ids, list) or len(token_ids) < 2:
                raise ValueError(f"Invalid token sequence at index {index}.")

            if token_ids[0] != EXPECTED_SPECIAL_TOKENS["<BOS>"]:
                raise ValueError(f"Missing BOS at record {index}.")

            if token_ids[-1] != EXPECTED_SPECIAL_TOKENS["<EOS>"]:
                raise ValueError(f"Missing EOS at record {index}.")

            if len(token_ids) > CONTEXT_LENGTH:
                raise ValueError(f"Context limit exceeded at record {index}.")

            if any(
                not isinstance(token_id, int)
                or token_id < 0
                or token_id >= len(self.vocabulary)
                for token_id in token_ids
            ):
                raise ValueError(f"Invalid token ID at record {index}.")

    def _forward_loss(self, input_ids, target_ids):
        logits = self.model(input_ids)

        loss = self.criterion(
            logits.reshape(-1, logits.size(-1)),
            target_ids.reshape(-1),
        )

        return logits, loss

    def dry_run(self):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        input_ids, target_ids = self.dataset[0]
        input_ids = input_ids.unsqueeze(0).to(DEVICE)
        target_ids = target_ids.unsqueeze(0).to(DEVICE)

        logits, loss = self._forward_loss(input_ids, target_ids)

        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Non-finite model output.")

        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite dry-run loss.")

        loss.backward()

        gradients = [
            parameter.grad
            for parameter in self.model.parameters()
            if parameter.grad is not None
        ]

        if not gradients:
            raise RuntimeError("No gradients were produced.")

        if not all(torch.isfinite(grad).all().item() for grad in gradients):
            raise FloatingPointError("Non-finite gradient in dry-run.")

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=1.0,
        )

        if not torch.isfinite(gradient_norm).item():
            raise FloatingPointError("Invalid gradient norm.")

        # No optimizer.step(): model weights are not updated.
        self.optimizer.zero_grad(set_to_none=True)
        self.model.eval()

        print("\n=== CANDIDATE V2 EXPANDED TRAINER DRY-RUN ===")
        print("Checkpoint:", INITIAL_CHECKPOINT_PATH.name)
        print("Dataset:", DATASET_PATH.name)
        print("Records:", len(self.dataset))
        print("Vocabulary:", len(self.vocabulary))
        print("Record types:", dict(sorted(self.record_types.items())))
        print("Lessons:", self.lesson_ids)
        print("Input shape:", tuple(input_ids.shape))
        print("Logits shape:", tuple(logits.shape))
        print("Dry-run loss:", round(loss.item(), 6))
        print("Gradient check: PASSED")
        print("Gradient clipping check: PASSED")
        print("Optimizer update: NOT PERFORMED")
        print("Checkpoint saved: NO")
        print("DRY-RUN: PASSED")

    def train(self, epochs=1):
        if epochs < 1:
            raise ValueError("Epochs must be at least 1.")

        if OUTPUT_CHECKPOINT_PATH.exists():
            raise FileExistsError(
                f"Refusing to overwrite: {OUTPUT_CHECKPOINT_PATH}"
            )

        history = []

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0.0
            total_tokens = 0

            for input_ids, target_ids in self.loader:
                input_ids = input_ids.to(DEVICE)
                target_ids = target_ids.to(DEVICE)

                self.optimizer.zero_grad(set_to_none=True)

                logits, loss = self._forward_loss(
                    input_ids,
                    target_ids,
                )

                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Non-finite training loss.")

                loss.backward()

                gradients = [
                    parameter.grad
                    for parameter in self.model.parameters()
                    if parameter.grad is not None
                ]

                if not gradients or not all(
                    torch.isfinite(grad).all().item()
                    for grad in gradients
                ):
                    self.optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError("Invalid gradients detected.")

                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0,
                )

                if not torch.isfinite(gradient_norm).item():
                    raise FloatingPointError("Invalid gradient norm.")

                self.optimizer.step()

                count = target_ids.numel()
                total_loss += loss.item() * count
                total_tokens += count

            mean_loss = total_loss / total_tokens
            history.append(mean_loss)

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Token-weighted loss: {mean_loss:.6f}"
            )

        payload = {
            "epoch": self.checkpoint["epoch"] + epochs,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "vocabulary_size": len(self.vocabulary),
            "vocabulary_file": VOCAB_PATH.name,
            "dataset_file": DATASET_PATH.name,
            "parent_checkpoint": INITIAL_CHECKPOINT_PATH.name,
            "metadata": {
                "experiment": "candidate_v2_expanded_training",
                "training_performed": True,
                "epochs_this_run": epochs,
                "mean_token_losses": history,
                "record_count": len(self.dataset),
                "record_types": dict(self.record_types),
                "lesson_ids": self.lesson_ids,
                "learning_rate": LEARNING_RATE,
                "batch_size": BATCH_SIZE,
                "device": str(DEVICE),
            },
        }

        fd, temp_name = tempfile.mkstemp(
            prefix="candidate_v2_training_",
            suffix=".tmp",
            dir=OUTPUT_CHECKPOINT_PATH.parent,
        )
        os.close(fd)
        temp_path = Path(temp_name)

        try:
            torch.save(payload, temp_path)

            if OUTPUT_CHECKPOINT_PATH.exists():
                raise FileExistsError(
                    f"Refusing to overwrite: {OUTPUT_CHECKPOINT_PATH}"
                )

            # On Windows, rename fails if destination already exists.
            os.rename(temp_path, OUTPUT_CHECKPOINT_PATH)

        finally:
            if temp_path.exists():
                temp_path.unlink()

        print("\nCANDIDATE_CHECKPOINT_SAVED:", OUTPUT_CHECKPOINT_PATH.name)
        return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        action="store_true",
        help="Perform actual training. Without this flag, only dry-run runs.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )
    args = parser.parse_args()

    trainer = CandidateV2ExpandedTrainer()

    if args.train:
        print("ACTUAL TRAINING MODE ENABLED")
        trainer.train(epochs=args.epochs)
    else:
        trainer.dry_run()


if __name__ == "__main__":
    main()
