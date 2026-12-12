from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ai_core.starv_silver_v4_1 import StarVSilver3Config, StarVSilver3LLM


@dataclass
class StarVSilver4Config(StarVSilver3Config):
    """Configuration for Version 4.2 LLM ('Starv Silver-4', 500,000 Word IDs / 5 Lakhs)."""

    vocab_size: int = 500000
    context_length: int = 128
    embedding_size: int = 96
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 2
    ffn_hidden_size: int = 288
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    dropout: float = 0.06
    version: str = "v4.2"
    version_name: str = "Starv Silver-4"


class StarVSilver4LLM(StarVSilver3LLM):
    """
    StarV Version 4.2 ('Starv Silver-4') LLM architecture scaling cleanly to a
    500,000-word (5 Lakh) Word-ID vocabulary across English, Tamil, Tanglish,
    Programming Languages, Google all-concepts/products, and General Knowledge.

    Includes memory-bounded ``chunked_cross_entropy_loss`` so 500K-class training
    stays well inside constrained CPU RAM without altering exact loss/gradients.
    """

    def __init__(self, config: StarVSilver4Config):
        super().__init__(config)
        self.version = getattr(config, "version", "v4.2")
        self.version_name = getattr(config, "version_name", "Starv Silver-4")

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        if seq_len > self.config.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context length "
                f"{self.config.context_length}."
            )
        x = self.embed_dropout(self.token_embedding(input_ids))
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        return self.final_norm(x)

    def chunked_cross_entropy_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        ignore_index: int = -100,
        chunk_tokens: int = 64,
    ) -> tuple[torch.Tensor, int]:
        """Compute exact cross-entropy over large 500K vocab in bounded token chunks."""
        hidden = self.forward_hidden(input_ids).reshape(-1, self.config.embedding_size)
        flat_targets = targets.reshape(-1)
        valid_mask = flat_targets != ignore_index
        valid_count = int(valid_mask.sum().item())
        if valid_count <= 0:
            return hidden.sum() * 0.0, 0

        hidden_valid = hidden[valid_mask]
        targets_valid = flat_targets[valid_mask]
        total_loss = hidden.new_zeros((), dtype=torch.float32)

        step = max(1, int(chunk_tokens))
        for start in range(0, valid_count, step):
            end = min(valid_count, start + step)
            logits_slice = F.linear(hidden_valid[start:end], self.lm_head.weight)
            total_loss = total_loss + F.cross_entropy(
                logits_slice,
                targets_valid[start:end],
                reduction="sum",
            )

        return total_loss / float(valid_count), valid_count
