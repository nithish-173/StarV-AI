from pathlib import Path
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
AI_CORE_PATH = ROOT / "ai_core"
DATASET_PATH = ROOT / "learning" / "dataset" / "tokenized_data.jsonl"
CHECKPOINT_PATH = AI_CORE_PATH / "personal_ai_model.pt"
VOCAB_PATH = AI_CORE_PATH / "vocabulary.json"

import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_core.model import PersonalAIModel
from ai_core.model_config import ModelConfig
from learning.training.training_dataset import TrainingDataset


class ModelEvaluator:
    """In-sample diagnostic evaluator; this is not held-out validation."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with VOCAB_PATH.open("r", encoding="utf-8-sig") as handle:
            vocabulary = json.load(handle)
        self.config = ModelConfig(
            vocab_size=len(vocabulary),
            context_length=256,
            embedding_size=256,
            num_layers=4,
            num_heads=4,
            dropout=0.1,
        )
        checkpoint = torch.load(
            CHECKPOINT_PATH, map_location="cpu", weights_only=True
        )
        self.model = PersonalAIModel(self.config)
        self.model.load_state_dict(checkpoint["model_state"], strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.dataset = TrainingDataset()

    def evaluate(self):
        total_loss = 0.0
        total_tokens = 0
        criterion = nn.CrossEntropyLoss(reduction="sum")
        with torch.no_grad():
            for input_ids, target_ids in self.dataset:
                input_ids = input_ids.to(self.device).long().view(-1)
                target_ids = target_ids.to(self.device).long().view(-1)
                if input_ids.numel() == 0 or input_ids.numel() != target_ids.numel():
                    raise ValueError("Dataset input/target lengths are empty or mismatched.")
                if input_ids.numel() > self.config.context_length:
                    raise ValueError("Dataset record exceeds model context length.")
                logits = self.model(input_ids.unsqueeze(0))
                total_loss += criterion(
                    logits.reshape(-1, self.config.vocab_size),
                    target_ids.reshape(-1),
                ).item()
                total_tokens += target_ids.numel()

        if total_tokens == 0:
            raise RuntimeError("No target tokens were evaluated.")
        mean_loss = total_loss / total_tokens
        perplexity = float(torch.exp(torch.tensor(mean_loss)).item())
        result = {
            "evaluation_scope": "IN_SAMPLE_DIAGNOSTIC_NOT_HELD_OUT",
            "records_or_items": len(self.dataset),
            "target_tokens": total_tokens,
            "token_weighted_mean_cross_entropy": mean_loss,
            "token_perplexity": perplexity,
            "training_performed": False,
        }
        print(json.dumps(result, indent=2))
        return result


if __name__ == "__main__":
    ModelEvaluator().evaluate()
