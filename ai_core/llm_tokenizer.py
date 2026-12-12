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
)


class StarVByteBPETokenizer:
    """Lossless byte-level BPE tokenizer for StarVLLM.

    Compatible with the SimpleTokenizer interface (`.vocab`, `.reverse_vocab`,
    `.encode()`, `.decode()`, `.save()`, `.load()`) while guaranteeing zero
    unknown tokens on arbitrary UTF-8 input via byte fallback.
    """

    _PRETOKENIZE_RE = re.compile(
        r"'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+"
    )

    def __init__(self, vocab=None, merges=None):
        self.special_tokens = {
            token: idx for idx, token in enumerate(SPECIAL_TOKENS)
        }
        self.vocab = dict(self.special_tokens)

        if vocab is not None:
            self.vocab = {
                str(token): int(token_id) for token, token_id in vocab.items()
            }
        else:
            for byte_val in range(256):
                byte_token = f"<0x{byte_val:02X}>"
                if byte_token not in self.vocab:
                    self.vocab[byte_token] = len(self.vocab)

        self.merges = [tuple(pair) for pair in (merges or [])]
        self.merge_ranks = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._byte_token_to_int = {
            f"<0x{b:02X}>": b for b in range(256)
        }
        self._refresh_reverse_vocab()

    def _refresh_reverse_vocab(self):
        self.reverse_vocab = {
            token_id: token for token, token_id in self.vocab.items()
        }

    @classmethod
    def _pretokenize(cls, text):
        if not text:
            return []
        return cls._PRETOKENIZE_RE.findall(text)

    @staticmethod
    def _word_to_byte_tokens(piece):
        return tuple(f"<0x{b:02X}>" for b in piece.encode("utf-8"))

    @staticmethod
    def _apply_merge(symbols, pair, merged_token):
        new_symbols = []
        i = 0
        n = len(symbols)
        first, second = pair
        while i < n:
            if i + 1 < n and symbols[i] == first and symbols[i + 1] == second:
                new_symbols.append(merged_token)
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        return tuple(new_symbols)

    def train(self, texts, target_vocab_size=1024, min_frequency=2):
        """Learn BPE merges over UTF-8 byte sequences from training texts."""
        base_size = len(SPECIAL_TOKENS) + 256
        if target_vocab_size < base_size:
            raise ValueError(
                f"target_vocab_size must be at least {base_size}."
            )

        self.vocab = dict(self.special_tokens)
        for byte_val in range(256):
            self.vocab[f"<0x{byte_val:02X}>"] = len(self.vocab)

        self.merges = []
        word_freqs = Counter()
        for text in texts:
            if not text:
                continue
            for piece in self._pretokenize(text):
                word_freqs[self._word_to_byte_tokens(piece)] += 1

        while len(self.vocab) < target_vocab_size:
            pair_counts = Counter()
            for symbols, freq in word_freqs.items():
                if len(symbols) < 2:
                    continue
                for idx in range(len(symbols) - 1):
                    pair_counts[(symbols[idx], symbols[idx + 1])] += freq

            if not pair_counts:
                break

            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < min_frequency:
                break

            merged_token = f"{best_pair[0]}+{best_pair[1]}"
            if merged_token in self.vocab:
                break

            self.vocab[merged_token] = len(self.vocab)
            self.merges.append(best_pair)

            new_word_freqs = Counter()
            for symbols, freq in word_freqs.items():
                new_word_freqs[
                    self._apply_merge(symbols, best_pair, merged_token)
                ] += freq
            word_freqs = new_word_freqs

        self.merge_ranks = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._refresh_reverse_vocab()

    def _bpe_encode_piece(self, piece):
        symbols = self._word_to_byte_tokens(piece)
        if len(symbols) <= 1 or not self.merge_ranks:
            return list(symbols)

        while len(symbols) >= 2:
            best_pair = None
            best_rank = None
            for idx in range(len(symbols) - 1):
                pair = (symbols[idx], symbols[idx + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            merged_token = f"{best_pair[0]}+{best_pair[1]}"
            symbols = self._apply_merge(symbols, best_pair, merged_token)

        return list(symbols)

    def _encode_plain_text(self, text):
        ids = []
        for piece in self._pretokenize(text):
            for tok in self._bpe_encode_piece(piece):
                ids.append(self.vocab.get(tok, self.vocab["<UNK>"]))
        return ids

    def encode(self, text, add_bos=True, add_eos=False):
        """Encode text (recognizing inline special tokens) into token IDs."""
        if not isinstance(text, str):
            text = str(text)

        special_pattern = "|".join(
            re.escape(tok) for tok in SPECIAL_TOKENS
        )
        parts = re.split(f"({special_pattern})", text)

        token_ids = []
        if add_bos:
            token_ids.append(self.vocab["<BOS>"])

        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                token_ids.append(self.vocab[part])
            else:
                token_ids.extend(self._encode_plain_text(part))

        if add_eos:
            token_ids.append(self.vocab["<EOS>"])

        return token_ids

    def _token_to_bytes(self, token):
        if token in self._byte_token_to_int:
            return bytes([self._byte_token_to_int[token]])
        if "+" in token:
            parts = token.split("+")
            raw = bytearray()
            for part in parts:
                b = self._byte_token_to_int.get(part)
                if b is None:
                    return b""
                raw.append(b)
            return bytes(raw)
        return token.encode("utf-8", errors="replace")

    def decode(self, token_ids, skip_special_tokens=True):
        """Decode token IDs back into a UTF-8 string."""
        raw = bytearray()
        chunks = []

        for token_id in token_ids:
            token = self.reverse_vocab.get(int(token_id), "")
            if not token:
                continue
            if token in self.special_tokens:
                if not skip_special_tokens:
                    if raw:
                        chunks.append(raw.decode("utf-8", errors="replace"))
                        raw.clear()
                    chunks.append(token)
                continue
            raw.extend(self._token_to_bytes(token))

        if raw:
            chunks.append(raw.decode("utf-8", errors="replace"))

        return "".join(chunks)

    def format_chat(self, user_text, assistant_text=None, system_text=None):
        """Format a single-turn StarV chat prompt (and optional target reply)."""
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
            "tokenizer_type": "StarVByteBPETokenizer",
            "version": 1,
            "vocab": self.vocab,
            "merges": [list(pair) for pair in self.merges],
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            payload = json.load(file)

        if "vocab" in payload and "merges" in payload:
            return cls(
                vocab=payload["vocab"],
                merges=payload["merges"],
            )

        raise ValueError(f"Unsupported tokenizer payload in {file_path}")
