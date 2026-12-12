"""Shared contracts, canonical enums, and immutable records for StarV P1 V1.3 lexing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Optional


class CanonicalCategory(StrEnum):
    """Canonical code lexical-token categories defined in P1 V1.3 Section 3."""

    KEYWORD = "KEYWORD"
    IDENTIFIER = "IDENTIFIER"
    OPERATOR = "OPERATOR"
    DELIMITER = "DELIMITER"
    NUMERIC_LITERAL = "NUMERIC_LITERAL"
    STRING_LITERAL = "STRING_LITERAL"
    BOOLEAN_OR_NULL_LITERAL = "BOOLEAN_OR_NULL_LITERAL"
    OTHER_LANGUAGE_LITERAL = "OTHER_LANGUAGE_LITERAL"
    INTERPOLATION_BOUNDARY = "INTERPOLATION_BOUNDARY"
    TEMPLATE_OR_FSTRING_BOUNDARY = "TEMPLATE_OR_FSTRING_BOUNDARY"


class RegionClass(StrEnum):
    """Primary region classification labels defined in P1 V1.3 Section 6."""

    CODE = "CODE"
    PROSE = "PROSE"
    COMMENT = "COMMENT"
    TERMINAL_OUTPUT = "TERMINAL_OUTPUT"
    STRUCTURED_DATA = "STRUCTURED_DATA"
    MARKUP = "MARKUP"
    UNCLASSIFIED = "UNCLASSIFIED"


class ValidationStatus(StrEnum):
    """Fail-closed evaluation statuses defined in P1 V1.3 Section 11."""

    PASS = "PASS"
    FAIL = "FAIL"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    UNSUPPORTED = "UNSUPPORTED"
    INVALID_INPUT = "INVALID_INPUT"


ELIGIBLE_COUNTING_REGIONS = frozenset(
    {RegionClass.CODE, RegionClass.STRUCTURED_DATA, RegionClass.MARKUP}
)


@dataclass(frozen=True, slots=True)
class SourceSpan:
    """Zero-based half-open Unicode character span [start, end) in exact source."""

    start: int
    end: int

    def slice_from(self, source: str) -> str:
        return source[self.start : self.end]


@dataclass(frozen=True, slots=True)
class RawFragment:
    """Contiguous raw fragment covering original source[start:end] without edits."""

    start: int
    end: int
    raw_type: str
    text: str
    region: RegionClass = RegionClass.CODE
    sub_language: Optional[str] = None
    is_comment: bool = False
    is_whitespace: bool = False
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class CanonicalToken:
    """Canonical code lexical token carrying exact fragment spans from source."""

    category: CanonicalCategory
    text: str
    start: int
    end: int
    fragment_spans: tuple[SourceSpan, ...]
    language: str
    region: RegionClass = RegionClass.CODE
    subtype: Optional[str] = None


@dataclass(frozen=True, slots=True)
class LexerAnalysisResult:
    """Complete read-only P1 V1.3 analysis payload for a single source input."""

    source: str
    language: str
    dialect: Optional[str]
    lexer_name: str
    lexer_version: str
    grammar_version: Optional[str]
    normalization_version: str
    validation_status: ValidationStatus
    source_offset_validation: ValidationStatus
    classification_validation: ValidationStatus
    code_lexical_token_count: Optional[int]
    prose_word_count: int
    utf8_byte_count: int
    complete_spans: tuple[RawFragment, ...]
    canonical_tokens: tuple[CanonicalToken, ...]
    prose_spans: tuple[SourceSpan, ...] = ()
    diagnostics: tuple[str, ...] = field(default_factory=tuple)
