"""Script-aware lossless UTF-8 Byte-BPE tokenizer for StarV_V4-BPE-Exp (Phase B / Phase H).

Fixes the Tamil-character byte fragmentation bottleneck observed in legacy
``ai_core.llm_tokenizer.StarVByteBPETokenizer`` while keeping zero ``<UNK>``
on arbitrary Unicode text and maintaining the StarV chat/special-token API.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

SPECIAL_TOKENS: tuple[str, ...] = (
    "<PAD>",
    "<UNK>",
    "<BOS>",
    "<EOS>",
    "<USER>",
    "<ASSISTANT>",
    "<SYSTEM>",
)


class StarVMultilingualCodeBPETokenizer:
    """Lossless script-aware Byte-BPE tokenizer (English, Tamil, Tanglish, Code)."""

    # Groups Tamil Unicode spans (including pulli/vowel combining signs U+0B80..U+0BFF),
    # English words/contractions, short digit chunks (<=3), code operators/symbols,
    # and newlines/horizontal whitespace cleanly without altering source characters.
    _PRETOKENIZE_RE = re.compile(
        r"'(?:s|t|re|ve|m|ll|d)"
        r"| ?[A-Za-z]+"
        r"| ?[\u0B80-\u0BFF]+"
        r"|[0-9]{1,3}"
        r"| ?[^\sA-Za-z0-9\u0B80-\u0BFF]+"
        r"|\r?\n"
        r"|[ \t]+"
    )

    def __init__(
        self,
        vocab: Optional[dict[str, int]] = None,
        merges: Optional[Iterable[tuple[str, str] | list[str]]] = None,
    ) -> None:
        self.special_tokens: dict[str, int] = {
            token: idx for idx, token in enumerate(SPECIAL_TOKENS)
        }
        if vocab is not None:
            self.vocab: dict[str, int] = {str(tok): int(idx) for tok, idx in vocab.items()}
            self.special_tokens = {
                tok: self.vocab[tok] for tok in SPECIAL_TOKENS if tok in self.vocab
            }
        else:
            self.vocab = dict(self.special_tokens)
            for byte_val in range(256):
                byte_token = f"<0x{byte_val:02X}>"
                if byte_token not in self.vocab:
                    self.vocab[byte_token] = len(self.vocab)

        self.merges: list[tuple[str, str]] = [
            (str(pair[0]), str(pair[1])) for pair in (merges or [])
        ]
        self.merge_ranks: dict[tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._byte_token_to_int: dict[str, int] = {
            f"<0x{b:02X}>": b for b in range(256)
        }
        self._refresh_reverse_vocab()

    def _refresh_reverse_vocab(self) -> None:
        self.reverse_vocab: dict[int, str] = {
            token_id: token for token, token_id in self.vocab.items()
        }
        self._encode_piece_cached.cache_clear()

    @classmethod
    def _pretokenize(cls, text: str) -> list[str]:
        if not text:
            return []
        return cls._PRETOKENIZE_RE.findall(text)

    @staticmethod
    def _piece_to_byte_tokens(piece: str) -> tuple[str, ...]:
        return tuple(f"<0x{b:02X}>" for b in piece.encode("utf-8", errors="strict"))

    @staticmethod
    def _apply_merge(symbols: tuple[str, ...], pair: tuple[str, str], merged_token: str) -> tuple[str, ...]:
        out: list[str] = []
        i = 0
        n = len(symbols)
        first, second = pair
        while i < n:
            if i + 1 < n and symbols[i] == first and symbols[i + 1] == second:
                out.append(merged_token)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        return tuple(out)

    def train(
        self,
        texts: Iterable[str],
        *,
        target_vocab_size: int = 32768,
        min_frequency: int = 2,
    ) -> dict[str, int]:
        """Deterministically learn BPE merges with indexed pair tracking."""
        base_size = len(SPECIAL_TOKENS) + 256
        if target_vocab_size < base_size:
            raise ValueError(f"target_vocab_size must be at least {base_size}.")
        if min_frequency < 1:
            raise ValueError("min_frequency must be positive.")

        self.vocab = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.special_tokens = dict(self.vocab)
        for byte_val in range(256):
            self.vocab[f"<0x{byte_val:02X}>"] = len(self.vocab)
        self.merges = []

        piece_counts: Counter[tuple[str, ...]] = Counter()
        for text in texts:
            if not text:
                continue
            for piece in self._pretokenize(str(text)):
                piece_counts[self._piece_to_byte_tokens(piece)] += 1

        words: list[tuple[str, ...]] = list(piece_counts.keys())
        freqs: list[int] = [piece_counts[w] for w in words]

        pair_counts: Counter[tuple[str, str]] = Counter()
        pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)
        for wi, syms in enumerate(words):
            if len(syms) < 2:
                continue
            f = freqs[wi]
            for pos in range(len(syms) - 1):
                pair = (syms[pos], syms[pos + 1])
                pair_counts[pair] += f
                pair_to_words[pair].add(wi)

        while len(self.vocab) < target_vocab_size and pair_counts:
            # Deterministic selection: highest count, lexicographic pair tie-break.
            best_pair: Optional[tuple[str, str]] = None
            best_freq = 0
            for pair, count in pair_counts.items():
                if count <= 0:
                    continue
                if count > best_freq or (count == best_freq and best_pair is not None and pair < best_pair):
                    best_pair = pair
                    best_freq = count

            if best_pair is None or best_freq < min_frequency:
                break

            merged_token = f"{best_pair[0]}+{best_pair[1]}"
            if merged_token in self.vocab:
                del pair_counts[best_pair]
                pair_to_words.pop(best_pair, None)
                continue

            self.vocab[merged_token] = len(self.vocab)
            self.merges.append(best_pair)

            affected = list(pair_to_words.get(best_pair, ()))
            for wi in affected:
                old_syms = words[wi]
                f = freqs[wi]
                for pos in range(len(old_syms) - 1):
                    p = (old_syms[pos], old_syms[pos + 1])
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                    word_set = pair_to_words.get(p)
                    if word_set is not None:
                        word_set.discard(wi)
                        if not word_set:
                            pair_to_words.pop(p, None)

                new_syms = self._apply_merge(old_syms, best_pair, merged_token)
                words[wi] = new_syms
                for pos in range(len(new_syms) - 1):
                    p = (new_syms[pos], new_syms[pos + 1])
                    pair_counts[p] += f
                    pair_to_words[p].add(wi)

        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._refresh_reverse_vocab()
        return {
            "vocab_size": len(self.vocab),
            "merges_learned": len(self.merges),
            "unique_pretokens": len(words),
        }

    @lru_cache(maxsize=32768)
    def _encode_piece_cached(self, piece: str) -> tuple[int, ...]:
        symbols = self._piece_to_byte_tokens(piece)
        while len(symbols) >= 2 and self.merge_ranks:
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
            symbols = self._apply_merge(symbols, best_pair, f"{best_pair[0]}+{best_pair[1]}")

        unk_id = self.vocab["<UNK>"]
        return tuple(self.vocab.get(tok, unk_id) for tok in symbols)

    def _encode_plain_text(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in self._pretokenize(text):
            ids.extend(self._encode_piece_cached(piece))
        return ids

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = True,
        add_eos: bool = False,
        max_length: Optional[int] = None,
        truncation: bool = False,
        pad_to_length: Optional[int] = None,
    ) -> list[int]:
        if not isinstance(text, str):
            text = str(text)

        special_pattern = "|".join(re.escape(tok) for tok in SPECIAL_TOKENS)
        parts = re.split(f"({special_pattern})", text)

        token_ids: list[int] = []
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

        if truncation and max_length is not None and len(token_ids) > max_length:
            token_ids = token_ids[:max_length]

        if pad_to_length is not None and len(token_ids) < pad_to_length:
            pad_id = self.vocab["<PAD>"]
            token_ids.extend([pad_id] * (pad_to_length - len(token_ids)))

        return token_ids

    def count_ordinary_tokens(self, text: str) -> int:
        """Count non-special BPE tokens strictly per P1 V1.3 measurement rules."""
        special_ids = set(self.special_tokens.values())
        ids = self.encode(text, add_bos=False, add_eos=False)
        return sum(1 for tid in ids if tid not in special_ids)

    def _token_to_bytes(self, token: str) -> bytes:
        if token in self._byte_token_to_int:
            return bytes([self._byte_token_to_int[token]])
        if "+" in token:
            raw = bytearray()
            for part in token.split("+"):
                b = self._byte_token_to_int.get(part)
                if b is None:
                    return b""
                raw.append(b)
            return bytes(raw)
        return token.encode("utf-8", errors="replace")

    def decode(self, token_ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        chunks: list[str] = []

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

    def format_chat(
        self,
        user_text: str,
        assistant_text: Optional[str] = None,
        system_text: Optional[str] = None,
    ) -> str:
        parts: list[str] = []
        if system_text:
            parts.append(f"<SYSTEM>{system_text.strip()}\n")
        parts.append(f"<USER>{user_text.strip()}\n<ASSISTANT>")
        if assistant_text is not None:
            parts.append(f"{assistant_text.strip()}")
        return "".join(parts)

    def save(self, file_path: str | Path) -> str:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer_type": "StarVMultilingualCodeBPETokenizer",
            "version": "1.0.0",
            "vocab": self.vocab,
            "merges": [list(pair) for pair in self.merges],
        }
        serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".bpe_tok_", suffix=".tmp", dir=str(path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @classmethod
    def load(cls, file_path: str | Path) -> "StarVMultilingualCodeBPETokenizer":
        with Path(file_path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if "vocab" in payload and "merges" in payload:
            return cls(vocab=payload["vocab"], merges=payload["merges"])
        raise ValueError(f"Unsupported tokenizer payload in {file_path}")
