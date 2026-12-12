"""StarV V4-BPE-Exp P1 V1.3 offline lexical-token analyzer and normalization pipeline."""

from __future__ import annotations

from typing import Optional

from .adapters import (
    ADAPTER_SPECS,
    UnsupportedDialectError,
    lex_pygments_raw,
    lex_python_raw,
    validate_language_dialect,
)
from .classification import (
    classify_html_fragments,
    classify_structured_fragments,
    count_prose_words,
    lex_shell_with_transcript_separation,
)
from .contracts import (
    CanonicalCategory,
    CanonicalToken,
    LexerAnalysisResult,
    RawFragment,
    RegionClass,
    SourceSpan,
    ValidationStatus,
)
from .env_guard import EnvironmentLockError, verify_environment_lock
from .grammars import (
    PATHS_GRAMMAR_VERSION,
    PSEUDOCODE_GRAMMAR_VERSION,
    lex_paths_identifiers,
    lex_pseudocode,
)
from .normalization import NORMALIZATION_VERSION, normalize_pygments_stream, normalize_python_stream
from .offsets import (
    validate_code_prose_disjointness,
    validate_complete_reconstruction,
    validate_filtered_tokens,
)

__all__ = [
    "CanonicalCategory",
    "CanonicalToken",
    "LexerAnalysisResult",
    "RawFragment",
    "RegionClass",
    "SourceSpan",
    "ValidationStatus",
    "analyze_source",
    "count_code_lexical_tokens",
    "count_prose_words",
    "verify_environment_lock",
]


def _fail_result(
    source: str,
    language: str,
    dialect: Optional[str],
    lexer_name: str,
    lexer_version: str,
    grammar_version: Optional[str],
    status: ValidationStatus,
    diagnostics: list[str],
    *,
    complete_spans: tuple[RawFragment, ...] = (),
    canonical_tokens: tuple[CanonicalToken, ...] = (),
    offset_status: ValidationStatus = ValidationStatus.FAIL,
    class_status: ValidationStatus = ValidationStatus.FAIL,
) -> LexerAnalysisResult:
    try:
        byte_len = len(source.encode("utf-8", errors="strict")) if isinstance(source, str) else 0
    except UnicodeEncodeError:
        byte_len = 0
    return LexerAnalysisResult(
        source=source,
        language=language,
        dialect=dialect,
        lexer_name=lexer_name,
        lexer_version=lexer_version,
        grammar_version=grammar_version,
        normalization_version=NORMALIZATION_VERSION,
        validation_status=status,
        source_offset_validation=offset_status,
        classification_validation=class_status,
        code_lexical_token_count=None,
        prose_word_count=0,
        utf8_byte_count=byte_len,
        complete_spans=complete_spans,
        canonical_tokens=canonical_tokens,
        diagnostics=tuple(diagnostics),
    )


def analyze_source(
    source: str,
    language: str,
    *,
    dialect: Optional[str] = None,
    transcript_mode: bool = False,
    force_python_fallback: bool = False,
    enforce_env_lock: bool = True,
) -> LexerAnalysisResult:
    """Analyze source read-only, enforcing P1 V1.3 canonical normalization and invariants."""
    if not isinstance(source, str):
        return _fail_result("", language, dialect, "none", "unknown", None, ValidationStatus.INVALID_INPUT, ["Source must be str"])
    try:
        "".join(ch for ch in source).encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        return _fail_result(source, language, dialect, "none", "unknown", None, ValidationStatus.INVALID_INPUT, [f"Invalid Unicode: {exc}"])

    if enforce_env_lock:
        try:
            verify_environment_lock()
        except EnvironmentLockError as exc:
            return _fail_result(source, language, dialect, "env_guard", "unknown", None, ValidationStatus.FAIL, [str(exc)])

    lang = language.lower().strip()
    lexer_version = "2.21.0"
    grammar_version: Optional[str] = None
    prose_spans: tuple[SourceSpan, ...] = ()
    prose_words = 0

    try:
        if lang == "python":
            lexer_version = "3.12.9+2.21.0" if force_python_fallback else "3.12.9"
            py_res = lex_python_raw(source, force_fallback=force_python_fallback)
            lexer_name = py_res.lexer_name
            if py_res.used_fallback:
                lexer_version = "2.21.0"
            complete_spans = py_res.fragments
            norm_status, canonical_tokens, norm_diags = normalize_python_stream(complete_spans, py_res.used_fallback)
            if not py_res.syntax_complete and norm_status == ValidationStatus.PASS:
                # Incomplete fragment fallback succeeded cleanly, but flag review if syntax was truncated
                pass
        elif lang in ("pseudocode", "algorithms_pseudocode"):
            grammar_version = PSEUDOCODE_GRAMMAR_VERSION
            lexer_name = "custom_pseudocode_lexer"
            lexer_version = PSEUDOCODE_GRAMMAR_VERSION
            complete_spans, canonical_tokens, g_errs = lex_pseudocode(source)
            norm_status = ValidationStatus.INVALID_INPUT if g_errs else ValidationStatus.PASS
            norm_diags = g_errs
        elif lang in ("paths_operators", "paths_operators_identifiers", "paths"):
            grammar_version = PATHS_GRAMMAR_VERSION
            lexer_name = "custom_paths_identifiers_lexer"
            lexer_version = PATHS_GRAMMAR_VERSION
            complete_spans, canonical_tokens, g_errs = lex_paths_identifiers(source)
            norm_status = ValidationStatus.INVALID_INPUT if g_errs else ValidationStatus.PASS
            norm_diags = g_errs
        elif lang in ADAPTER_SPECS:
            validate_language_dialect(lang, dialect)
            if lang in ("bash", "powershell", "batch"):
                lexer_name, complete_spans = lex_shell_with_transcript_separation(
                    source, lang, dialect, transcript_mode=transcript_mode
                )
            else:
                lexer_name, complete_spans = lex_pygments_raw(source, lang, dialect)

            if lang == "html":
                complete_spans, prose_spans, prose_words = classify_html_fragments(complete_spans)
            elif lang in ("json", "xml", "ini", "toml", "yaml"):
                complete_spans, prose_spans, prose_words = classify_structured_fragments(complete_spans, lang)

            norm_status, canonical_tokens, norm_diags = normalize_pygments_stream(complete_spans, lang)
        else:
            return _fail_result(source, language, dialect, "none", "unknown", None, ValidationStatus.UNSUPPORTED, [f"Unknown language: {language!r}"])
    except UnsupportedDialectError as exc:
        return _fail_result(source, language, dialect, "dialect_guard", lexer_version, grammar_version, ValidationStatus.UNSUPPORTED, [str(exc)])
    except Exception as exc:
        return _fail_result(source, language, dialect, "exception_trap", lexer_version, grammar_version, ValidationStatus.FAIL, [f"{type(exc).__name__}: {exc}"])

    # Layer 1 & Layer 2 offset + disjointness validations (never return PASS if any invariant fails)
    rec_status, rec_errs = validate_complete_reconstruction(source, complete_spans)
    tok_status, tok_errs = validate_filtered_tokens(source, canonical_tokens)
    dis_status, dis_errs = validate_code_prose_disjointness(canonical_tokens, prose_spans)
    unclass_errs = [
        f"Unclassified region {f.start}..{f.end}: {f.text!r}"
        for f in complete_spans
        if f.region == RegionClass.UNCLASSIFIED and not f.is_error
    ]

    all_diags = list(norm_diags) + rec_errs + tok_errs + dis_errs + unclass_errs
    offset_ok = (rec_status == ValidationStatus.PASS) and (tok_status == ValidationStatus.PASS)
    class_ok = (dis_status == ValidationStatus.PASS) and (not unclass_errs)

    if norm_status != ValidationStatus.PASS:
        overall = norm_status
    elif not offset_ok or not class_ok:
        overall = ValidationStatus.FAIL
    else:
        overall = ValidationStatus.PASS

    return LexerAnalysisResult(
        source=source,
        language=lang,
        dialect=dialect,
        lexer_name=lexer_name,
        lexer_version=lexer_version,
        grammar_version=grammar_version,
        normalization_version=NORMALIZATION_VERSION,
        validation_status=overall,
        source_offset_validation=ValidationStatus.PASS if offset_ok else ValidationStatus.FAIL,
        classification_validation=ValidationStatus.PASS if class_ok else ValidationStatus.FAIL,
        code_lexical_token_count=len(canonical_tokens) if overall == ValidationStatus.PASS else None,
        prose_word_count=prose_words,
        utf8_byte_count=len(source.encode("utf-8")),
        complete_spans=complete_spans,
        canonical_tokens=canonical_tokens,
        prose_spans=prose_spans,
        diagnostics=tuple(all_diags),
    )


def count_code_lexical_tokens(source: str, language: str, **kwargs) -> int:
    """Return canonical lexical-token count or raise ValueError if validation does not PASS."""
    res = analyze_source(source, language, **kwargs)
    if res.validation_status != ValidationStatus.PASS or res.code_lexical_token_count is None:
        raise ValueError(f"Fail-closed status={res.validation_status}: {res.diagnostics}")
    return res.code_lexical_token_count
