import json
import re
from pathlib import Path


class SemanticPairTokenizerV7:
    """
    V7 tokenizer for pair-aware semantic classification.

    Format:

        <BOS> Sentence A <SEP> Sentence B <EOS>

    Segment IDs:

        0 -> Sentence A
        1 -> Sentence B
    """

    SPECIAL_TOKENS = [
        "<PAD>",
        "<UNK>",
        "<BOS>",
        "<EOS>",
        "<SEP>",
    ]

    def __init__(self, vocabulary=None):
        if vocabulary is None:
            vocabulary = {}

        self.token_to_id = vocabulary

        self.id_to_token = {
            idx: token
            for token, idx in vocabulary.items()
        }

    @staticmethod
    def normalize(text):
        text = str(text).strip().lower()
        text = re.sub(r"\s+", " ", text)
        return text

    @staticmethod
    def tokenize(text):
        text = SemanticPairTokenizerV7.normalize(text)

        return re.findall(
            r"[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)?|[^\w\s]",
            text
        )

    @classmethod
    def build_from_vocabulary_file(cls, vocabulary_path):
        vocabulary_path = Path(vocabulary_path)

        with open(
            vocabulary_path,
            "r",
            encoding="utf-8"
        ) as file:
            data = json.load(file)

        base_vocabulary = data["vocabulary"]

        vocabulary = {}

        # Preserve existing vocabulary IDs.
        for token, token_id in base_vocabulary.items():
            vocabulary[token] = token_id

        # Add <SEP> if it does not already exist.
        if "<SEP>" not in vocabulary:
            next_id = max(vocabulary.values()) + 1
            vocabulary["<SEP>"] = next_id

        tokenizer = cls(vocabulary)

        tokenizer.validate()

        return tokenizer

    def validate(self):
        required_tokens = [
            "<PAD>",
            "<UNK>",
            "<BOS>",
            "<EOS>",
            "<SEP>",
        ]

        for token in required_tokens:
            if token not in self.token_to_id:
                raise ValueError(
                    f"Missing required token: {token}"
                )

        ids = list(self.token_to_id.values())

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Duplicate vocabulary IDs detected."
            )

        sorted_ids = sorted(ids)

        expected_ids = list(
            range(len(sorted_ids))
        )

        if sorted_ids != expected_ids:
            raise ValueError(
                "Vocabulary IDs are not continuous."
            )

        if self.token_to_id["<PAD>"] != 0:
            raise ValueError(
                "<PAD> must have ID 0."
            )

        if self.token_to_id["<UNK>"] != 1:
            raise ValueError(
                "<UNK> must have ID 1."
            )

        if self.token_to_id["<BOS>"] != 2:
            raise ValueError(
                "<BOS> must have ID 2."
            )

        if self.token_to_id["<EOS>"] != 3:
            raise ValueError(
                "<EOS> must have ID 3."
            )

    def encode_pair(
        self,
        text_a,
        text_b,
        max_length=256,
    ):
        tokens_a = self.tokenize(text_a)
        tokens_b = self.tokenize(text_b)

        # Reserve three positions:
        #
        # <BOS>
        # <SEP>
        # <EOS>
        #
        max_content_length = max_length - 3

        if max_content_length < 0:
            raise ValueError(
                "max_length must be at least 3."
            )

        # Split available content space between
        # Sentence A and Sentence B.
        max_a = max_content_length // 2
        max_b = max_content_length - max_a

        tokens_a = tokens_a[:max_a]
        tokens_b = tokens_b[:max_b]

        # Final pair sequence:
        #
        # <BOS> + A + <SEP> + B + <EOS>
        tokens = (
            ["<BOS>"]
            + tokens_a
            + ["<SEP>"]
            + tokens_b
            + ["<EOS>"]
        )

        # Segment 0:
        # <BOS> + Sentence A + <SEP>
        #
        # Segment 1:
        # Sentence B + <EOS>
        segment_ids = (
            [0] * (len(tokens_a) + 2)
            +
            [1] * (len(tokens_b) + 1)
        )

        token_ids = [
            self.token_to_id.get(
                token,
                self.token_to_id["<UNK>"]
            )
            for token in tokens
        ]

        # Safety check before padding.
        if len(token_ids) > max_length:
            token_ids = token_ids[:max_length]
            segment_ids = segment_ids[:max_length]

        attention_mask = [1] * len(token_ids)

        # Pad to exactly max_length.
        padding_length = max_length - len(token_ids)

        if padding_length > 0:
            pad_id = self.token_to_id["<PAD>"]

            token_ids.extend(
                [pad_id] * padding_length
            )

            segment_ids.extend(
                [0] * padding_length
            )

            attention_mask.extend(
                [0] * padding_length
            )

        # Final consistency check.
        if not (
            len(token_ids)
            == len(segment_ids)
            == len(attention_mask)
            == max_length
        ):
            raise RuntimeError(
                "V7 tokenizer produced inconsistent "
                "sequence lengths."
            )

        return {
            "token_ids": token_ids,
            "segment_ids": segment_ids,
            "attention_mask": attention_mask,
        }

    def decode(self, token_ids):
        tokens = []

        for token_id in token_ids:
            token = self.id_to_token.get(
                token_id,
                "<UNK>"
            )

            tokens.append(token)

        return tokens

    def save(self, path):
        path = Path(path)

        data = {
            "version": "7.0",
            "type": "pair_tokenizer",
            "special_tokens": self.SPECIAL_TOKENS,
            "vocabulary": self.token_to_id,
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

        tokenizer = cls(
            data["vocabulary"]
        )

        tokenizer.validate()

        return tokenizer