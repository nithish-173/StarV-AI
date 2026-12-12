"""Stage 2 language lexer adapter registry (16 approved languages)."""

from __future__ import annotations

from .pygments_adapters import (
    ADAPTER_SPECS,
    FORBIDDEN_SESSION_LEXERS,
    SUPPORTED_SQL_DIALECTS,
    UnsupportedDialectError,
    lex_pygments_raw,
    validate_language_dialect,
)
from .python_adapter import PythonRawLexResult, lex_python_raw

ALL_SUPPORTED_ADAPTER_LANGUAGES = ("python", *ADAPTER_SPECS.keys())

__all__ = [
    "ALL_SUPPORTED_ADAPTER_LANGUAGES",
    "ADAPTER_SPECS",
    "FORBIDDEN_SESSION_LEXERS",
    "PythonRawLexResult",
    "SUPPORTED_SQL_DIALECTS",
    "UnsupportedDialectError",
    "lex_pygments_raw",
    "lex_python_raw",
    "validate_language_dialect",
]
