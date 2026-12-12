from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class StarVLLMConfig:
    """Configuration for the upgraded StarV decoder-only Transformer LLM."""

    vocab_size: int = 1024
    context_length: int = 512
    embedding_size: int = 256
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 2
    ffn_hidden_size: int = 768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    dropout: float = 0.05

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def _precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device=None,
):
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    )
    positions = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [batch, heads, seq_len, head_dim]
    seq_len = x.shape[2]
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rotated_even = x_even * cos - x_odd * sin
    rotated_odd = x_even * sin + x_odd * cos
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """Grouped-Query Causal Self-Attention with RoPE."""

    def __init__(self, config: StarVLLMConfig):
        super().__init__()
        if config.embedding_size % config.num_heads != 0:
            raise ValueError("embedding_size must be divisible by num_heads.")
        if config.num_heads % config.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads.")

        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.kv_repeat = config.num_heads // config.num_kv_heads
        self.head_dim = config.embedding_size // config.num_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE.")

        self.q_proj = nn.Linear(
            config.embedding_size,
            self.num_heads * self.head_dim,
            bias=False,
        )
        self.k_proj = nn.Linear(
            config.embedding_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
        )
        self.v_proj = nn.Linear(
            config.embedding_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            config.embedding_size,
            bias=False,
        )
        self.dropout = config.dropout

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        q = (
            self.q_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        q = _apply_rope(q, rope_cos, rope_sin)
        k = _apply_rope(k, rope_cos, rope_sin)

        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attn_out = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.num_heads * self.head_dim)
        )
        return self.o_proj(attn_out)


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, config: StarVLLMConfig):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.embedding_size,
            config.ffn_hidden_size,
            bias=False,
        )
        self.up_proj = nn.Linear(
            config.embedding_size,
            config.ffn_hidden_size,
            bias=False,
        )
        self.down_proj = nn.Linear(
            config.ffn_hidden_size,
            config.embedding_size,
            bias=False,
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(self.dropout(hidden))


class TransformerDecoderBlock(nn.Module):
    """Pre-norm decoder block with RMSNorm, GQA+RoPE, and SwiGLU."""

    def __init__(self, config: StarVLLMConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.embedding_size, eps=config.rms_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.embedding_size, eps=config.rms_norm_eps)
        self.ffn = SwiGLUFFN(config)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), rope_cos, rope_sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class StarVLLM(nn.Module):
    """Upgraded StarV decoder-only causal language model."""

    def __init__(self, config: StarVLLMConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_size,
            padding_idx=0,
        )
        self.embed_dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [TransformerDecoderBlock(config) for _ in range(config.num_layers)]
        )
        self.final_norm = RMSNorm(
            config.embedding_size,
            eps=config.rms_norm_eps,
        )
        self.lm_head = nn.Linear(
            config.embedding_size,
            config.vocab_size,
            bias=False,
        )
        # Weight tying improves sample efficiency and reduces parameter footprint.
        self.lm_head.weight = self.token_embedding.weight

        head_dim = config.embedding_size // config.num_heads
        cos, sin = _precompute_rope_freqs(
            head_dim,
            config.context_length,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        if seq_len > self.config.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context length "
                f"{self.config.context_length}."
            )

        x = self.embed_dropout(self.token_embedding(input_ids))
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        x = self.final_norm(x)
        return self.lm_head(x)
