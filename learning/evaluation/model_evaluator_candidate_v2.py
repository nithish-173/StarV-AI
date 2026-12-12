from pathlib import Path
import json
import sys

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_core.model import PersonalAIModel
from ai_core.model_config import ModelConfig
from learning.training.training_dataset import TrainingDataset


CHECKPOINT_PATH = ROOT / "ai_core" / "personal_ai_model_candidate_v2_trained.pt"
VOCAB_PATH = ROOT / "ai_core" / "vocabulary_candidate_v2.json"
DATASET_PATH = ROOT / "learning" / "dataset" / "tokenized_data_candidate_v4.jsonl"


class CandidateV2ModelEvaluator:
    """Read-only in-sample diagnostic evaluator for Candidate V2."""

    def __init__(self):
        self.device = torch.device("cpu")

        for path in (CHECKPOINT_PATH, VOCAB_PATH, DATASET_PATH):
            if not path.is_file():
                raise FileNotFoundError(path)

        with VOCAB_PATH.open("r", encoding="utf-8") as handle:
            self.vocabulary = json.load(handle)

        if len(self.vocabulary) != 325:
            raise ValueError("Unexpected candidate vocabulary size.")

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=False,
        )

        metadata = checkpoint.get("metadata", {})

        if metadata.get("training_performed") is not True:
            raise ValueError("Expected a trained candidate checkpoint.")

        if checkpoint.get("vocabulary_size") != len(self.vocabulary):
            raise ValueError("Checkpoint/vocabulary size mismatch.")

        if checkpoint.get("vocabulary_file") != VOCAB_PATH.name:
            raise ValueError("Checkpoint vocabulary file mismatch.")

        if checkpoint.get("dataset_file") != DATASET_PATH.name:
            raise ValueError("Checkpoint dataset file mismatch.")

        self.config = ModelConfig(
            vocab_size=len(self.vocabulary),
            context_length=256,
            embedding_size=256,
            num_layers=4,
            num_heads=4,
            dropout=0.1,
        )

        self.model = PersonalAIModel(self.config)
        self.model.load_state_dict(
            checkpoint["model_state"],
            strict=True,
        )
        self.model.to(self.device)
        self.model.eval()

        self.dataset = TrainingDataset(DATASET_PATH)

        if len(self.dataset) != 130:
            raise ValueError("Expected 130 candidate records.")

        self.checkpoint_name = CHECKPOINT_PATH.name
        self.checkpoint_epoch = checkpoint.get("epoch")

    def evaluate(self):
        total_loss = 0.0
        total_tokens = 0
        criterion = nn.CrossEntropyLoss(reduction="sum")

        with torch.no_grad():
            for input_ids, target_ids in self.dataset:
                input_ids = input_ids.to(self.device).long().view(-1)
                target_ids = target_ids.to(self.device).long().view(-1)

                if input_ids.numel() == 0 or input_ids.numel() != target_ids.numel():
                    raise ValueError("Empty or mismatched input/target lengths.")

                if input_ids.numel() > self.config.context_length:
                    raise ValueError("Dataset record exceeds context length.")

                if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
                    raise ValueError("Input token ID outside vocabulary.")

                if torch.any(target_ids < 0) or torch.any(target_ids >= self.config.vocab_size):
                    raise ValueError("Target token ID outside vocabulary.")

                logits = self.model(input_ids.unsqueeze(0))

                if not torch.isfinite(logits).all().item():
                    raise FloatingPointError("Non-finite model output.")

                loss = criterion(
                    logits.reshape(-1, self.config.vocab_size),
                    target_ids.reshape(-1),
                )

                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Non-finite evaluation loss.")

                total_loss += loss.item()
                total_tokens += target_ids.numel()

        if total_tokens == 0:
            raise RuntimeError("No target tokens evaluated.")

        mean_loss = total_loss / total_tokens
        perplexity = float(torch.exp(torch.tensor(mean_loss)).item())

        result = {
            "evaluation_scope": "IN_SAMPLE_DIAGNOSTIC_NOT_HELD_OUT",
            "checkpoint": self.checkpoint_name,
            "checkpoint_epoch": self.checkpoint_epoch,
            "records_or_items": len(self.dataset),
            "target_tokens": total_tokens,
            "vocabulary_size": len(self.vocabulary),
            "token_weighted_mean_cross_entropy": mean_loss,
            "token_perplexity": perplexity,
            "training_performed_during_evaluation": False,
            "checkpoint_modified": False,
            "benchmark_modified": False,
        }

        print(json.dumps(result, indent=2))
        return result


if __name__ == "__main__":
    CandidateV2ModelEvaluator().evaluate()
