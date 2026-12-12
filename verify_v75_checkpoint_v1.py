
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
CORE = ROOT / "ai_core"

CHECKPOINT = CORE / "semantic_pair_transformer_v7_5.pt"
VOCAB_FILE = CORE / "semantic_pair_transformer_v7_5_vocabulary.json"

print("=" * 65)
print("PERSONAL-AI — V7.5 CHECKPOINT COMPATIBILITY AUDIT")
print("=" * 65)

for path in (CHECKPOINT, VOCAB_FILE):
    if not path.is_file():
        raise FileNotFoundError(f"Required file missing: {path}")
    print(f"\nFound: {path.name}")
    print(f"Size: {path.stat().st_size:,} bytes")

with VOCAB_FILE.open("r", encoding="utf-8") as file:
    vocab = json.load(file)

if not isinstance(vocab, dict):
    raise ValueError("Vocabulary JSON must contain an object.")

token_to_id = vocab.get("token_to_id")
id_to_token = vocab.get("id_to_token")

if not isinstance(token_to_id, dict) or not isinstance(id_to_token, dict):
    raise ValueError(
        "Expected vocabulary keys: token_to_id and id_to_token."
    )

print(f"\nVocabulary token count: {len(token_to_id)}")
print(f"ID-to-token count: {len(id_to_token)}")

required_tokens = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<SEP>"]
for token in required_tokens:
    print(f"Token {token}: {'OK' if token in token_to_id else 'MISSING'}")

if len(set(token_to_id.values())) != len(token_to_id):
    raise ValueError("Duplicate token IDs detected.")

if not all(isinstance(value, int) for value in token_to_id.values()):
    raise ValueError("Vocabulary token IDs must be integers.")

print("\nLoading checkpoint safely on CPU...")
try:
    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )
except TypeError:
    raise RuntimeError(
        "This PyTorch version lacks weights_only support. "
        "Do not retry with unrestricted pickle loading automatically."
    )

if not isinstance(checkpoint, dict):
    raise ValueError("Unexpected checkpoint format.")

print("Checkpoint top-level keys:")
for key, value in checkpoint.items():
    if isinstance(value, dict):
        print(f"  {key}: dictionary with {len(value)} entries")
    elif isinstance(value, torch.Tensor):
        print(f"  {key}: tensor {tuple(value.shape)}")
    else:
        print(f"  {key}: {type(value).__name__}")

state_dict = checkpoint.get("model_state_dict", checkpoint)
if not isinstance(state_dict, dict):
    raise ValueError("Could not locate a model state dictionary.")

embedding_keys = [
    key for key in state_dict
    if "embedding" in key.casefold() and "weight" in key.casefold()
]
print("\nPotential embedding weight tensors:")
for key in embedding_keys:
    value = state_dict[key]
    if isinstance(value, torch.Tensor):
        print(f"  {key}: {tuple(value.shape)}")

print("\nAUDIT COMPLETE")
print("No training was performed.")
print("No checkpoint or vocabulary file was modified.")
print(
    "Compatibility is not yet confirmed: compare these results "
    "with the V7 architecture and tokenizer implementation."
)
