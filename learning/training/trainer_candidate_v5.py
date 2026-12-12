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
from torch.utils.data import Dataset

VOCAB_PATH = PROJECT_ROOT / "ai_core" / "vocabulary_candidate_v1.json"
DATASET_PATH = PROJECT_ROOT / "learning" / "dataset" / "tokenized_data_candidate_v3.jsonl"
INITIAL_CHECKPOINT_PATH = PROJECT_ROOT / "ai_core" / "personal_ai_model_candidate_v4.pt"
OUTPUT_CHECKPOINT_PATH = PROJECT_ROOT / "ai_core" / "personal_ai_model_candidate_v5.pt"


class CandidateV5Trainer:
    def __init__(self):
        self.device = torch.device("cpu")

        with VOCAB_PATH.open("r", encoding="utf-8") as file:
            self.vocabulary = json.load(file)

        self.config = ModelConfig(
            vocab_size=len(self.vocabulary),
            context_length=256,
            embedding_size=256,
            num_layers=4,
            num_heads=4,
            dropout=0.1,
        )
        self.model = PersonalAIModel(self.config).to(self.device)

        if not INITIAL_CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(INITIAL_CHECKPOINT_PATH)

        checkpoint = torch.load(
            INITIAL_CHECKPOINT_PATH,
            map_location=self.device,
            weights_only=False,
        )

        if checkpoint.get("vocabulary_size") != len(self.vocabulary):
            raise ValueError("Checkpoint and vocabulary sizes do not match.")

        self.model.load_state_dict(checkpoint["model_state"], strict=True)

        with DATASET_PATH.open("r", encoding="utf-8") as file:
            self.records = [json.loads(line) for line in file if line.strip()]

        if not self.records:
            raise ValueError("Candidate training dataset is empty.")

        class AnswerMaskDataset(Dataset):
            def __init__(self, records, vocabulary):
                self.records = records
                self.inverse_vocabulary = {token_id: token for token, token_id in vocabulary.items()}

            def __len__(self):
                return len(self.records)

            def __getitem__(self, index):
                record = self.records[index]
                token_ids = record["token_ids"]
                tokens = [self.inverse_vocabulary[token_id] for token_id in token_ids]
                separator = next(
                    (j for j in range(len(tokens) - 1)
                     if tokens[j] == "answer" and tokens[j + 1] == ":"),
                    None,
                )

                if record.get("type") == "qa":
                    if separator is None:
                        raise ValueError(f"QA record {index} has no answer separator.")
                    answer_start = separator + 2
                    mask = [j >= answer_start - 1 for j in range(len(token_ids) - 1)]
                    if not any(mask):
                        raise ValueError(f"QA record {index} has an empty answer mask.")
                else:
                    mask = [True] * (len(token_ids) - 1)

                return (
                    index,
                    torch.tensor(token_ids[:-1], dtype=torch.long),
                    torch.tensor(token_ids[1:], dtype=torch.long),
                    torch.tensor(mask, dtype=torch.bool),
                )

        self.dataset = AnswerMaskDataset(self.records, self.vocabulary)
        self.loader = DataLoader(self.dataset, batch_size=1, shuffle=True)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.0001)

        self.start_epoch = 0

        for record in self.dataset.records:
            token_ids = record["token_ids"]
            if any(not isinstance(token, int) or token < 0 or token >= len(self.vocabulary)
                   for token in token_ids):
                raise ValueError("Dataset contains token IDs outside the vocabulary.")
            if record.get("lesson_id") not in {"T0_01", "T0_02", "T0_03"}:
                raise ValueError("Held-out lesson detected in candidate training data.")

    def train(self, epochs=1):
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        if OUTPUT_CHECKPOINT_PATH.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing checkpoint: {OUTPUT_CHECKPOINT_PATH}"
            )

        self.model.train()
        history = []

        for epoch in range(self.start_epoch, self.start_epoch + epochs):
            total_loss = 0.0
            token_count = 0

            for record_index, input_ids, target_ids, target_mask in self.loader:
                input_ids = input_ids.to(self.device)
                target_ids = target_ids.to(self.device)
                target_mask = target_mask.to(self.device)

                self.optimizer.zero_grad(set_to_none=True)
                logits = self.model(input_ids)
                selected_logits = logits[target_mask]
                selected_targets = target_ids[target_mask]
                if selected_targets.numel() == 0:
                    raise ValueError("Batch contains no selected loss targets.")
                loss = self.criterion(selected_logits, selected_targets)

                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Non-finite training loss.")

                loss.backward()
                if not all(
                    parameter.grad is None or torch.isfinite(parameter.grad).all().item()
                    for parameter in self.model.parameters()
                ):
                    self.optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError("Non-finite gradient detected.")

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                count = target_ids.numel()
                total_loss += loss.item() * count
                token_count += count

            mean_loss = total_loss / max(token_count, 1)
            history.append(mean_loss)
            print(f"Epoch {epoch + 1} | Token-weighted loss: {mean_loss:.4f}")

        payload = {
            "epoch": self.start_epoch + epochs,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "vocabulary_size": len(self.vocabulary),
            "vocabulary_file": VOCAB_PATH.name,
            "dataset_file": DATASET_PATH.name,
            "parent_checkpoint": INITIAL_CHECKPOINT_PATH.name,
            "note": "Candidate training checkpoint; not promoted to production.",
            "mean_token_losses": history,
        }

        # Exclusive create: never overwrite an existing candidate.
        with OUTPUT_CHECKPOINT_PATH.open("xb") as file:
            torch.save(payload, file)

        print("CANDIDATE_CHECKPOINT_SAVED:", OUTPUT_CHECKPOINT_PATH.name)
        return history


if __name__ == "__main__":
    trainer = CandidateV5Trainer()
    print("CANDIDATE_TRAINER_INITIALIZED")
    print("DATASET_RECORDS:", len(trainer.dataset))
    print("VOCABULARY_SIZE:", len(trainer.vocabulary))
    print("DEVICE:", trainer.device)
    print("TRAINING_NOT_STARTED: call trainer.train(epochs=1) explicitly")
