import json
import torch
from pathlib import Path

from ai_core.semantic_pair_transformer_v7 import (
    SemanticPairTransformerV7,
)
from learning.dataset.semantic_pair_tokenizer_v7 import (
    SemanticPairTokenizerV7,
)

ROOT = Path(__file__).resolve().parent
CORE = ROOT / "ai_core"

CHECKPOINT = CORE / "semantic_pair_transformer_v7_5.pt"
VOCABULARY = CORE / "semantic_pair_transformer_v7_5_vocabulary.json"

torch.manual_seed(42)
device = torch.device("cpu")

print("READ-ONLY V7.5 COMPATIBILITY TEST")
print("-" * 45)

with VOCABULARY.open("r", encoding="utf-8") as f:
    vocab_data = json.load(f)

token_to_id = {
    str(token): int(token_id)
    for token, token_id in vocab_data["token_to_id"].items()
}

assert token_to_id["<PAD>"] == 0
assert token_to_id["<UNK>"] == 1
assert token_to_id["<BOS>"] == 2
assert token_to_id["<EOS>"] == 3
assert token_to_id["<SEP>"] in token_to_id.values()
assert set(token_to_id.values()) == set(range(len(token_to_id)))

tokenizer = SemanticPairTokenizerV7()
tokenizer.token_to_id = token_to_id
tokenizer.id_to_token = {
    token_id: token
    for token, token_id in token_to_id.items()
}

print("Vocabulary validation: PASS")
print("Vocabulary size:", len(token_to_id))

encoded = tokenizer.encode_pair(
    "The CPU performs arithmetic operations.",
    "A processor executes mathematical calculations.",
)

token_ids = encoded["token_ids"][:256]
segment_ids = encoded["segment_ids"][:256]
attention_mask = encoded["attention_mask"][:256]

assert len(token_ids) > 0
assert len(token_ids) == len(segment_ids) == len(attention_mask)
assert len(token_ids) <= 256
assert all(0 <= token_id < len(token_to_id) for token_id in token_ids)
assert all(segment_id in (0, 1) for segment_id in segment_ids)
assert all(mask in (0, 1) for mask in attention_mask)
assert any(mask == 1 for mask in attention_mask)

print("Tokenizer pair encoding: PASS")
print("Encoded sequence length:", len(token_ids))
print("Active tokens:", sum(attention_mask))

model = SemanticPairTransformerV7(
    vocab_size=len(token_to_id),
    embedding_dim=128,
    num_heads=4,
    num_layers=2,
    feedforward_dim=256,
    max_sequence_length=256,
    dropout=0.1,
    num_segments=2,
).to(device)

state = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=True,
)

model.load_state_dict(state, strict=True)
model.eval()

print("V7.5 checkpoint strict load: PASS")

input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
input_segments = torch.tensor([segment_ids], dtype=torch.long, device=device)
input_mask = torch.tensor([attention_mask], dtype=torch.long, device=device)

with torch.inference_mode():
    logits = model(
        input_ids,
        input_segments,
        attention_mask=input_mask,
    )

assert logits.shape == (1,)
assert torch.isfinite(logits).all().item()

print("Forward pass: PASS")
print("Output shape:", tuple(logits.shape))
print("Finite logit:", float(logits.item()))
print("-" * 45)
print("RESULT: ALL COMPATIBILITY CHECKS PASSED")
print("No training performed. No checkpoint saved.")
