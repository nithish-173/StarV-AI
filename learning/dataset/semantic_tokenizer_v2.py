import json
import re
from pathlib import Path


class SemanticTokenizerV2:
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"

    SPECIAL_TOKENS = [
        PAD_TOKEN,
        UNK_TOKEN,
        BOS_TOKEN,
        EOS_TOKEN,
    ]

    def __init__(self, vocabulary=None):
        self.vocab = {}
        self.id_to_token = {}

        if vocabulary:
            self.vocab = {
                str(token): int(index)
                for token, index in vocabulary.items()
            }

            self.id_to_token = {
                int(index): str(token)
                for token, index in self.vocab.items()
            }

        else:
            self._initialize_special_tokens()

    def _initialize_special_tokens(self):
        self.vocab = {}
        self.id_to_token = {}

        for index, token in enumerate(self.SPECIAL_TOKENS):
            self.vocab[token] = index
            self.id_to_token[index] = token

    def normalize(self, text):
        text = str(text).lower().strip()

        # Keep words, numbers and useful punctuation.
        text = re.sub(
            r"([.,!?;:()])",
            r" \1 ",
            text
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()

    def tokenize(self, text):
        text = self.normalize(text)

        if not text:
            return []

        # Word + punctuation tokenization.
        return re.findall(
            r"[a-z0-9_]+|[.,!?;:()]",
            text
        )

    def build_vocabulary(self, texts):
        self._initialize_special_tokens()

        tokens = set()

        for text in texts:
            for token in self.tokenize(text):
                tokens.add(token)

        # Stable deterministic ordering.
        for token in sorted(tokens):
            if token not in self.vocab:
                index = len(self.vocab)

                self.vocab[token] = index
                self.id_to_token[index] = token

        return self.vocab

    def encode(self, text, add_special_tokens=True):
        tokens = self.tokenize(text)

        token_ids = []

        if add_special_tokens:
            token_ids.append(
                self.vocab[self.BOS_TOKEN]
            )

        for token in tokens:
            token_ids.append(
                self.vocab.get(
                    token,
                    self.vocab[self.UNK_TOKEN]
                )
            )

        if add_special_tokens:
            token_ids.append(
                self.vocab[self.EOS_TOKEN]
            )

        return token_ids

    def decode(
        self,
        token_ids,
        remove_special_tokens=True
    ):
        tokens = []

        for token_id in token_ids:
            token = self.id_to_token.get(
                int(token_id),
                self.UNK_TOKEN
            )

            if (
                remove_special_tokens
                and token in self.SPECIAL_TOKENS
            ):
                continue

            tokens.append(token)

        return tokens

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "version": "2.0",
            "special_tokens": self.SPECIAL_TOKENS,
            "vocabulary": self.vocab
        }

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False
            )

    @classmethod
    def load(cls, path):
        path = Path(path)

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:
            data = json.load(file)

        # Saved V2 vocabulary format:
        #
        # {
        #     "version": "2.0",
        #     "special_tokens": [...],
        #     "vocabulary": {
        #         "<PAD>": 0,
        #         "<UNK>": 1,
        #         ...
        #     }
        # }
        #
        # Load the actual vocabulary dictionary.
        if "vocabulary" in data:
            vocabulary = data["vocabulary"]
        else:
            # Backward compatibility for a raw
            # token -> ID vocabulary file.
            vocabulary = data

        tokenizer = cls(vocabulary)

        # Make sure special tokens exist and their
        # reverse mapping is correct.
        for index, token in enumerate(
            cls.SPECIAL_TOKENS
        ):
            if token not in tokenizer.vocab:
                tokenizer.vocab[token] = index

            tokenizer.id_to_token[
                tokenizer.vocab[token]
            ] = token

        return tokenizer

    def __len__(self):
        return len(self.vocab)