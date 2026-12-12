from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from ai_core.starv_llm import RMSNorm, TransformerDecoderBlock, _precompute_rope_freqs


@dataclass
class StarVBrainConfig:
    """Configuration for the 52,000-word Brain architecture."""

    vocab_size: int = 52000
    context_length: int = 256
    embedding_size: int = 160
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 2
    ffn_hidden_size: int = 448
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    dropout: float = 0.06

    def to_dict(self):
        return asdict(self)


class StarVBrainLLM(nn.Module):
    """
    StarV Brain Architecture built for separate 52,000 word-ID tokenization,
    two-stage pre-training (web/domain text) and post-training (natural conversation).
    """

    def __init__(self, config: StarVBrainConfig):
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
        # Weight tying links input word embeddings with next-word output projections.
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
                f"Sequence length {seq_len} exceeds context_length {self.config.context_length}."
            )
        x = self.embed_dropout(self.token_embedding(input_ids))
        for block in self.layers:
            x = block(x, self.rope_cos, self.rope_sin)
        x = self.final_norm(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate_text(
        self,
        tokenizer,
        prompt_text,
        max_new_tokens=60,
        temperature=0.0,
        top_k=20,
        repetition_penalty=1.25,
    ):
        self.eval()
        cleaned = str(prompt_text or "").strip()
        if not cleaned:
            return ""
        formatted = (
            cleaned
            if "<ASSISTANT>" in cleaned
            else tokenizer.format_chat(cleaned)
        )
        token_ids = tokenizer.encode(formatted, add_bos=True, add_eos=False)
        if len(token_ids) >= self.config.context_length:
            token_ids = token_ids[-(self.config.context_length - 1) :]

        device = next(self.parameters()).device
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)

        stop_ids = {
            tokenizer.vocab["<EOS>"],
            tokenizer.vocab["<PAD>"],
            tokenizer.vocab["<BOS>"],
            tokenizer.vocab["<USER>"],
        }
        unk_id = tokenizer.vocab["<UNK>"]

        generated = []
        for _ in range(max_new_tokens):
            ctx = input_ids[:, -self.config.context_length :]
            logits = self(ctx)[:, -1, :].squeeze(0)
            logits[unk_id] = float("-inf")
            logits[tokenizer.vocab["<PAD>"]] = float("-inf")

            if repetition_penalty and repetition_penalty > 1.0 and generated:
                for prev_id in set(generated[-20:]):
                    if logits[prev_id] > 0:
                        logits[prev_id] /= repetition_penalty
                    else:
                        logits[prev_id] *= repetition_penalty

            if temperature and temperature > 0.0:
                scaled = logits / temperature
                if top_k and top_k > 0:
                    k = min(int(top_k), scaled.numel())
                    top_vals, _ = torch.topk(scaled, k)
                    scaled = scaled.masked_fill(
                        scaled < top_vals[-1],
                        float("-inf"),
                    )
                probs = torch.softmax(scaled, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())
            else:
                next_id = int(torch.argmax(logits, dim=-1).item())

            if next_id in stop_ids:
                break
            generated.append(next_id)
            input_ids = torch.cat(
                [input_ids, torch.tensor([[next_id]], dtype=torch.long, device=device)],
                dim=1,
            )

        return tokenizer.decode(generated).strip()
