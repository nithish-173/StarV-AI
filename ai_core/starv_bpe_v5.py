"""StarV Version 5.0 BPE Architecture & Tokenizer Helper.

Combines compact script-aware multilingual+code BPE subwords with a deeper
6-layer StarVLLM Transformer body so parameter capacity concentrates in the
reasoning/attention layers (>80% of weights) instead of a bloated Word-ID table.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.starv_llm import StarVLLM, StarVLLMConfig

_BPE_MODULE_PATH = PROJECT_ROOT / "experiments" / "StarV_V4-BPE-Exp" / "tokenizer" / "bpe_tokenizer.py"


def load_bpe_tokenizer_class():
    """Load StarVMultilingualCodeBPETokenizer from StarV_V4-BPE-Exp without path collisions."""
    spec = importlib.util.spec_from_file_location("starv_bpe_tokenizer_mod", _BPE_MODULE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate BPE tokenizer module at {_BPE_MODULE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["starv_bpe_tokenizer_mod"] = mod
    spec.loader.exec_module(mod)
    return mod.StarVMultilingualCodeBPETokenizer


StarVMultilingualCodeBPETokenizer = load_bpe_tokenizer_class()

STARV_BPE_V5_MODEL_PATH = PROJECT_ROOT / "ai_core" / "starv_bpe_v5.pt"
STARV_BPE_V5_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_bpe_v5_pretrained.pt"
STARV_BPE_V5_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_bpe_v5_tokenizer.json"


def build_bpe_v5_config(vocab_size: int, *, context_length: int = 192) -> StarVLLMConfig:
    """Create the balanced BPE-V5 StarVLLMConfig (>80% body weights)."""
    return StarVLLMConfig(
        vocab_size=int(vocab_size),
        context_length=int(context_length),
        embedding_size=256,
        num_layers=6,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_size=768,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        dropout=0.04,
    )


def encode_bpe_sft_pairs(tokenizer, records: list[dict], context_length: int):
    """Encode prompt/answer pairs with prompt tokens masked (-100) for causal SFT."""
    user_id = tokenizer.vocab["<USER>"]
    asst_id = tokenizer.vocab["<ASSISTANT>"]
    bos_id = tokenizer.vocab["<BOS>"]
    eos_id = tokenizer.vocab["<EOS>"]
    nl_ids = tokenizer.encode("\n", add_bos=False, add_eos=False)

    samples = []
    for rec in records:
        p_ids = tokenizer.encode(str(rec["prompt"]), add_bos=False, add_eos=False)
        a_ids = tokenizer.encode(str(rec["answer"]), add_bos=False, add_eos=False)

        prefix = [bos_id, user_id] + p_ids + nl_ids + [asst_id]
        max_ans = max(8, context_length - len(prefix))
        full = prefix + a_ids[:max_ans] + [eos_id]
        if len(full) > context_length + 1:
            full = full[: context_length + 1]

        inp = full[:-1]
        tgt = full[1:]
        prefix_len = max(0, len(prefix) - 1)
        masked_tgt = [(-100 if idx < prefix_len else tok) for idx, tok in enumerate(tgt)]
        if any(t != -100 for t in masked_tgt):
            samples.append((inp, masked_tgt))
    return samples


def generate_bpe_response(
    model: StarVLLM,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 80,
    repetition_penalty: float = 1.12,
    device: str = "cpu",
) -> str:
    """Deterministic greedy decode matching the BPE SFT prompt format."""
    model.eval()
    user_id = tokenizer.vocab["<USER>"]
    asst_id = tokenizer.vocab["<ASSISTANT>"]
    bos_id = tokenizer.vocab["<BOS>"]
    eos_id = tokenizer.vocab["<EOS>"]
    nl_ids = tokenizer.encode("\n", add_bos=False, add_eos=False)

    prompt_ids = [bos_id, user_id] + tokenizer.encode(prompt, add_bos=False, add_eos=False) + nl_ids + [asst_id]
    max_ctx = model.config.context_length
    if len(prompt_ids) >= max_ctx:
        prompt_ids = prompt_ids[-(max_ctx - 1) :]

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated_ids: list[int] = []

    with torch.no_grad():
        for _ in range(max_new_tokens):
            if input_ids.shape[1] >= max_ctx:
                break
            logits = model(input_ids)[:, -1, :]
            if repetition_penalty != 1.0:
                for tok_id in set(generated_ids[-48:]):
                    val = logits[0, tok_id]
                    logits[0, tok_id] = val * repetition_penalty if val < 0 else val / repetition_penalty
            next_id = int(torch.argmax(logits[0]).item())
            if next_id in (eos_id, user_id, bos_id):
                break
            generated_ids.append(next_id)
            next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
            input_ids = torch.cat([input_ids, next_tensor], dim=1)

    return tokenizer.decode(generated_ids).strip()
