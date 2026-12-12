"""Canonical P2 prose word & code lexical-token counters backed by P1 V1.3."""

from __future__ import annotations

import hashlib
import unicodedata
from typing import Optional

from lexer import ValidationStatus, analyze_source, count_prose_words
from .contracts import CodeCountMetrics, ProseCountMetrics


class CorpusCountError(ValueError):
    """Raised when a text fails strict UTF-8 validation or canonical P1/P2 counting."""


def _validate_strict_utf8(text: str) -> bytes:
    if not isinstance(text, str):
        raise CorpusCountError("Record text must be a str.")
    if not text.strip():
        raise CorpusCountError("Record text cannot be empty or whitespace-only.")
    try:
        return text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise CorpusCountError(f"Invalid Unicode / surrogate in text: {exc}") from exc


def detect_script_profile(text: str) -> tuple[bool, int, int, str]:
    """Inspect Unicode script coverage (specifically Tamil U+0B80..U+0BFF vs Latin) without altering text."""
    tamil_chars = 0
    tamil_combining = 0
    latin_chars = 0

    for ch in text:
        code = ord(ch)
        cat = unicodedata.category(ch)
        if 0x0B80 <= code <= 0x0BFF:
            tamil_chars += 1
            if cat.startswith("M"):
                tamil_combining += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z") or (cat.startswith("L") and "LATIN" in unicodedata.name(ch, "")):
            latin_chars += 1

    has_tamil = tamil_chars > 0
    if has_tamil and latin_chars > 0:
        script_mix = "Mixed_Tamil_Latin"
    elif has_tamil:
        script_mix = "Tamil"
    elif latin_chars > 0:
        script_mix = "Latin"
    else:
        script_mix = "Other"

    return has_tamil, tamil_combining, tamil_chars, script_mix


def analyze_prose_text(text: str) -> ProseCountMetrics:
    """Count whitespace-delimited lexical prose words without mutating or silently normalizing text."""
    raw_bytes = _validate_strict_utf8(text)
    word_count = count_prose_words(text)
    if word_count <= 0:
        raise CorpusCountError("Prose record contains zero lexical words (punctuation-only items excluded).")

    has_tamil, tamil_combining, tamil_chars, script_mix = detect_script_profile(text)
    return ProseCountMetrics(
        prose_word_count=word_count,
        utf8_byte_count=len(raw_bytes),
        sha256_raw=hashlib.sha256(raw_bytes).hexdigest(),
        nfc_status=unicodedata.is_normalized("NFC", text),
        nfkc_status=unicodedata.is_normalized("NFKC", text),
        has_tamil_script=has_tamil,
        tamil_char_count=tamil_chars,
        tamil_combining_mark_count=tamil_combining,
        script_mix=script_mix,
    )


def analyze_code_text(
    text: str,
    code_language: str,
    *,
    dialect: Optional[str] = None,
    transcript_mode: bool = False,
) -> CodeCountMetrics:
    """Analyze code using P1 V1.3 offline lexer and keep comments/prose separate from code token counts."""
    raw_bytes = _validate_strict_utf8(text)
    if not isinstance(code_language, str) or not code_language.strip():
        raise CorpusCountError("code_language must be a non-empty string for code records.")

    result = analyze_source(
        text,
        code_language,
        dialect=dialect,
        transcript_mode=transcript_mode,
        enforce_env_lock=True,
    )
    if result.validation_status != ValidationStatus.PASS:
        diag = "; ".join(result.diagnostics) or str(result.validation_status)
        raise CorpusCountError(f"P1 lexer rejected code record ({result.validation_status}): {diag}")

    if result.code_lexical_token_count is None or result.code_lexical_token_count <= 0:
        raise CorpusCountError("Code record produced zero canonical code lexical tokens.")

    comment_words = sum(
        count_prose_words(frag.text.lstrip("#/*-; \t"))
        for frag in result.complete_spans
        if frag.is_comment
    )

    return CodeCountMetrics(
        code_lexical_token_count=int(result.code_lexical_token_count),
        separated_prose_word_count=int(result.prose_word_count),
        separated_comment_word_count=int(comment_words),
        utf8_byte_count=len(raw_bytes),
        sha256_raw=hashlib.sha256(raw_bytes).hexdigest(),
        language=result.language,
        dialect=result.dialect,
        lexer_name=result.lexer_name,
        lexer_version=result.lexer_version,
        normalization_version=result.normalization_version,
        grammar_version=result.grammar_version,
    )
