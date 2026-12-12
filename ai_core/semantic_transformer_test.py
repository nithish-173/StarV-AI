import torch

from ai_core.semantic_transformer import SemanticTransformer
from learning.dataset.semantic_tokenizer_v2 import SemanticTokenizerV2


print("================================")
print("SEMANTIC TRANSFORMER TEST")
print("================================")


texts = [
    "The processor executes instructions.",
    "The CPU performs calculations.",
    "RAM temporarily stores data.",
    "An operating system manages hardware.",
]


tokenizer = SemanticTokenizerV2()
tokenizer.build_vocabulary(texts)

print("\nVocabulary size:")
print(len(tokenizer))


model = SemanticTransformer(
    vocab_size=len(tokenizer),
    embedding_dim=128,
    num_heads=4,
    num_layers=2,
    feedforward_dim=256,
    max_sequence_length=128
)

print("\nModel created successfully.")


sample = "The processor executes instructions."

token_ids = tokenizer.encode(sample)

print("\nSample:")
print(sample)

print("\nToken IDs:")
print(token_ids)


input_tensor = torch.tensor(
    token_ids,
    dtype=torch.long
)


with torch.no_grad():
    vector = model.encode(input_tensor)


print("\nOutput shape:")
print(vector.shape)

print("\nEmbedding dimension:")
print(vector.shape[-1])


if vector.shape == (1, 128):
    print("\nPASS: Transformer semantic vector generated.")
else:
    print("\nFAIL: Unexpected output shape.")


print("\n================================")
print("SEMANTIC TRANSFORMER TEST COMPLETE")
print("================================")