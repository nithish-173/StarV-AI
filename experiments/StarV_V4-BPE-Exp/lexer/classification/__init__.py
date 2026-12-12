"""Stage 5 source classification exports."""

from .engine import (
    CLASSIFICATION_VERSION,
    classify_html_fragments,
    classify_structured_fragments,
    count_prose_words,
    lex_shell_with_transcript_separation,
)

__all__ = [
    "CLASSIFICATION_VERSION",
    "classify_html_fragments",
    "classify_structured_fragments",
    "count_prose_words",
    "lex_shell_with_transcript_separation",
]
