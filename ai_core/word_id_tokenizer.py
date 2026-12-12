import json
import re
from collections import Counter
from pathlib import Path


SPECIAL_TOKENS = (
    "<PAD>",
    "<UNK>",
    "<BOS>",
    "<EOS>",
    "<USER>",
    "<ASSISTANT>",
    "<SYSTEM>",
    "\n",
)


class StarVWordIDTokenizer:
    """
    Separate word-level tokenizer with deterministic word <-> integer ID mapping.

    Designed for 52,000-word vocabularies while preserving lossless case-fallback
    lookup and clean round-trip reconstruction of punctuation and contractions.
    """

    _TOKEN_RE = re.compile(
        r"\n|[A-Za-z]+(?:'[A-Za-z]+)?|[\u0B80-\u0BFF]+|[0-9]+|[^\sA-Za-z0-9\u0B80-\u0BFF]"
    )

    def __init__(self, vocab=None):
        if vocab is not None:
            self.vocab = {str(k): int(v) for k, v in vocab.items()}
        else:
            self.vocab = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}

        self.special_tokens = {
            token: self.vocab[token]
            for token in SPECIAL_TOKENS
            if token in self.vocab
        }
        self._refresh_reverse_vocab()

    def _refresh_reverse_vocab(self):
        self.reverse_vocab = {idx: tok for tok, idx in self.vocab.items()}

    @classmethod
    def split_words(cls, text):
        if not text:
            return []
        return cls._TOKEN_RE.findall(str(text))

    def build_vocabulary(
        self,
        priority_texts,
        supplementary_words=None,
        target_vocab_size=52000,
    ):
        """
        Populate exact word -> ID mapping up to ``target_vocab_size`` words.
        High-frequency words from priority_texts receive the lowest IDs after
        special tokens, followed by curated supplementary words.
        """
        self.vocab = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}
        counts = Counter()

        for text in priority_texts or ():
            for tok in self.split_words(text):
                if tok in self.vocab:
                    continue
                counts[tok] += 1
                lower = tok.lower()
                if lower != tok:
                    counts[lower] += 1

        # Insert highest-frequency corpus words first (normal conversation + domains).
        for tok, _ in counts.most_common():
            if len(self.vocab) >= target_vocab_size:
                break
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab)

        # Fill remaining capacity cleanly from curated real-word supplementary bank.
        for raw_word in supplementary_words or ():
            if len(self.vocab) >= target_vocab_size:
                break
            w = str(raw_word).strip()
            if w and w not in self.vocab:
                self.vocab[w] = len(self.vocab)

        self.special_tokens = {
            token: self.vocab[token] for token in SPECIAL_TOKENS
        }
        self._refresh_reverse_vocab()
        return len(self.vocab)

    def extend_vocabulary(self, new_words, target_vocab_size=100000):
        """
        Append new unique words up to ``target_vocab_size`` without renumbering
        or altering any existing word IDs already present in ``self.vocab``.
        """
        for raw_word in new_words or ():
            if len(self.vocab) >= target_vocab_size:
                break
            word = str(raw_word).strip()
            if word and word not in self.vocab:
                self.vocab[word] = len(self.vocab)

        self.special_tokens = {
            token: self.vocab[token]
            for token in SPECIAL_TOKENS
            if token in self.vocab
        }
        self._refresh_reverse_vocab()
        return len(self.vocab)

    def _lookup_token_id(self, token):
        if token in self.vocab:
            return self.vocab[token]
        lower = token.lower()
        if lower in self.vocab:
            return self.vocab[lower]
        return self.vocab["<UNK>"]

    def encode(self, text, add_bos=True, add_eos=False):
        if not isinstance(text, str):
            text = str(text)

        special_pattern = "|".join(
            re.escape(tok) for tok in SPECIAL_TOKENS if tok != "\n"
        )
        parts = re.split(f"({special_pattern})", text)

        ids = []
        if add_bos:
            ids.append(self.vocab["<BOS>"])

        for part in parts:
            if not part:
                continue
            if part in self.special_tokens and part != "\n":
                ids.append(self.vocab[part])
            else:
                for tok in self.split_words(part):
                    ids.append(self._lookup_token_id(tok))

        if add_eos:
            ids.append(self.vocab["<EOS>"])
        return ids

    def decode(self, token_ids, skip_special_tokens=True):
        no_space_before = {".", ",", "!", "?", ";", ":", ")", "]", "}", "%", "'"}
        no_space_after = {"(", "[", "{", "$", "\n"}

        tokens = []
        for tid in token_ids:
            tok = self.reverse_vocab.get(int(tid), "<UNK>")
            if skip_special_tokens and tok in self.special_tokens and tok != "\n":
                continue
            tokens.append(tok)

        pieces = []
        prev = None
        for tok in tokens:
            if tok == "\n":
                pieces.append("\n")
                prev = tok
                continue
            if not pieces or prev is None or prev in no_space_after:
                pieces.append(tok)
            elif tok in no_space_before:
                pieces.append(tok)
            else:
                pieces.append(" " + tok)
            prev = tok

        return "".join(pieces).strip()

    def format_chat(self, user_text, assistant_text=None, system_text=None):
        parts = []
        if system_text:
            parts.append(f"<SYSTEM>{system_text.strip()}\n")
        parts.append(f"<USER>{user_text.strip()}\n<ASSISTANT>")
        if assistant_text is not None:
            parts.append(f"{assistant_text.strip()}")
        return "".join(parts)

    def save(self, file_path):
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer_type": "StarVWordIDTokenizer",
            "version": 1,
            "vocab_size": len(self.vocab),
            "vocab": self.vocab,
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            payload = json.load(file)
        return cls(vocab=payload["vocab"])
