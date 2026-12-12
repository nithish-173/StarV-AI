import re
import json
from pathlib import Path


class SimpleTokenizer:
    def __init__(self, vocabulary=None):
        self.special_tokens = {
            "<PAD>": 0,
            "<UNK>": 1,
            "<BOS>": 2,
            "<EOS>": 3
        }

        self.vocab = dict(self.special_tokens)

        if vocabulary:
            self.vocab.update(vocabulary)

        self.reverse_vocab = {
            token_id: token
            for token, token_id in self.vocab.items()
        }

    def tokenize(self, text):
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def build_vocabulary(self, texts):
        for text in texts:
            tokens = self.tokenize(text)

            for token in tokens:
                if token not in self.vocab:
                    token_id = len(self.vocab)

                    self.vocab[token] = token_id
                    self.reverse_vocab[token_id] = token

    def encode(self, text):
        tokens = self.tokenize(text)

        token_ids = [
            self.vocab.get(token, self.vocab["<UNK>"])
            for token in tokens
        ]

        return (
            [self.vocab["<BOS>"]]
            + token_ids
            + [self.vocab["<EOS>"]]
        )

    def decode(self, token_ids):
        tokens = []

        for token_id in token_ids:
            token = self.reverse_vocab.get(
                token_id,
                "<UNK>"
            )

            if token not in self.special_tokens:
                tokens.append(token)

        text = " ".join(tokens)

        # Attach common closing punctuation to the preceding word.
        for punctuation in (".", ",", "?", "!", ":", ";", "%", ")"):
            text = text.replace(" " + punctuation, punctuation)

        # Remove the extra space immediately after an opening parenthesis.
        text = text.replace("( ", "(")

        return text

    def save(self, file_path):
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                self.vocab,
                file,
                indent=2,
                ensure_ascii=False
            )

    def load(self, file_path):
        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:
            self.vocab = json.load(file)

        self.vocab = {
            token: int(token_id)
            for token, token_id in self.vocab.items()
        }

        self.reverse_vocab = {
            token_id: token
            for token, token_id in self.vocab.items()
        }


if __name__ == "__main__":
    tokenizer = SimpleTokenizer()

    training_text = [
        "A computer has a CPU.",
        "The CPU processes instructions.",
        "RAM stores temporary data.",
        "An SSD stores data permanently."
    ]

    tokenizer.build_vocabulary(training_text)

    text = "What is a CPU?"

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    print("=== STARV TOKENIZER ===")

    print(f"\nText:    {text}")
    print(f"Tokens:  {tokenizer.tokenize(text)}")
    print(f"Encoded: {encoded}")
    print(f"Decoded: {decoded}")
    print(f"Vocab size: {len(tokenizer.vocab)}")

    tokenizer.save(
        "ai-core/vocabulary.json"
    )

    print("\nTOKENIZER: WORKING")