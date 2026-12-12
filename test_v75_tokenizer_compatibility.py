
import json
from pathlib import Path

from learning.dataset.semantic_pair_tokenizer_v7 import (
    SemanticPairTokenizerV7,
)

ROOT = Path(__file__).resolve().parent
VOCAB_PATH = ROOT / "ai_core" / "semantic_pair_transformer_v7_5_vocabulary.json"

with VOCAB_PATH.open("r", encoding="utf-8") as file:
    data = json.load(file)

token_to_id = data["token_to_id"]

tokenizer = SemanticPairTokenizerV7(token_to_id)
tokenizer.validate()

result = tokenizer.encode_pair(
    "The CPU executes instructions.",
    "The processor runs program instructions.",
    max_length=256,
)

assert len(result["token_ids"]) == 256
assert len(result["segment_ids"]) == 256
assert len(result["attention_mask"]) == 256

assert result["token_ids"][0] == token_to_id["<BOS>"]
assert token_to_id["<SEP>"] in result["token_ids"]
assert result["token_ids"][0] != token_to_id["<PAD>"]

print("=" * 60)
print("V7.5 TOKENIZER COMPATIBILITY TEST")
print("=" * 60)
print("Vocabulary size:", len(token_to_id))
print("Encoded sequence length:", len(result["token_ids"]))
print("Segment IDs:", sorted(set(result["segment_ids"])))
print("Attention-mask active tokens:", sum(result["attention_mask"]))
print("Tokenizer compatibility test: PASSED")
print("No dataset or checkpoint files were modified.")
