from pathlib import Path

from learning.dataset.semantic_tokenizer_v2 import SemanticTokenizerV2


print("================================")
print("SEMANTIC TOKENIZER V2 TEST")
print("================================")


texts = [
    "The processor executes instructions.",
    "The CPU performs calculations.",
    "RAM temporarily stores data.",
    "An operating system manages hardware.",
]


tokenizer = SemanticTokenizerV2()

print("\nBuilding vocabulary...")
tokenizer.build_vocabulary(texts)

print("Vocabulary size:", len(tokenizer))

print("\nSpecial tokens:")
print(tokenizer.SPECIAL_TOKENS)


sample = "The processor executes instructions."

print("\nSample:")
print(sample)

tokens = tokenizer.tokenize(sample)

print("\nTokens:")
print(tokens)

token_ids = tokenizer.encode(sample)

print("\nToken IDs:")
print(token_ids)

decoded = tokenizer.decode(token_ids)

print("\nDecoded:")
print(decoded)


unknown_text = "The quantum processor manages applications."

print("\nUnknown-word test:")
print(unknown_text)

unknown_ids = tokenizer.encode(unknown_text)

print("Token IDs:")
print(unknown_ids)

print("Decoded:")
print(tokenizer.decode(unknown_ids))


vocab_file = (
    Path(__file__).parents[2]
    / "ai_core"
    / "semantic_vocabulary_v2.json"
)

tokenizer.save(vocab_file)

print("\nVocabulary saved:")
print(vocab_file)

loaded = SemanticTokenizerV2.load(vocab_file)

print("\nReload test:")
print("Loaded vocabulary size:", len(loaded))

print("\n================================")
print("TOKENIZER V2 TEST COMPLETE")
print("================================")