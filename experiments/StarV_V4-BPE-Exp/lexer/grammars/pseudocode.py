"""Custom deterministic grammar for Algorithms and Pseudocode (pseudo_v1.0)."""

from __future__ import annotations

import re

from ..contracts import CanonicalCategory, CanonicalToken, RawFragment, RegionClass, SourceSpan

PSEUDOCODE_GRAMMAR_VERSION = "pseudo_v1.0"

PSEUDO_KEYWORDS = frozenset({
    "ALGORITHM", "PROCEDURE", "FUNCTION", "BEGIN", "END", "IF", "THEN", "ELSE",
    "ELIF", "ENDIF", "FOR", "TO", "DOWNTO", "STEP", "DO", "WHILE", "ENDWHILE",
    "ENDFOR", "REPEAT", "UNTIL", "RETURN", "INPUT", "OUTPUT", "PRINT", "AND",
    "OR", "NOT", "IN", "MOD", "DIV", "BREAK", "CONTINUE", "LET", "SET", "SWAP",
})

PSEUDO_BOOL_NULL = frozenset({"TRUE", "FALSE", "NULL", "NIL", "NONE"})

_PSEUDO_TOKEN_RE = re.compile(
    r"(?P<WHITESPACE>\s+)"
    r"|(?P<COMMENT>//[^\n]*|#[^\n]*)"
    r'|(?P<STRING>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')'
    r"|(?P<NUMBER>0[xX][0-9A-Fa-f]+|\d+(?:\.\d+)?)"
    r"|(?P<OPERATOR><--|<-|:=|<=|>=|!=|<>|==|->|=>|\*\*|//|[≤≥≠←→×÷]|[+\-*/%=<>!&|^:])"
    r"|(?P<DELIMITER>[()\[\]{},;.])"
    r"|(?P<WORD>[^\W\d_][\w]*)"
    r"|(?P<UNKNOWN>.)",
    re.UNICODE,
)


def lex_pseudocode(source: str) -> tuple[tuple[RawFragment, ...], tuple[CanonicalToken, ...], list[str]]:
    """Lex Algorithms/Pseudocode deterministically preserving exact offsets and reconstruction."""
    raw_fragments: list[RawFragment] = []
    canonical_tokens: list[CanonicalToken] = []
    errors: list[str] = []

    for m in _PSEUDO_TOKEN_RE.finditer(source):
        kind = m.lastgroup
        start, end = m.start(), m.end()
        val = m.group()
        if kind == "WHITESPACE":
            raw_fragments.append(RawFragment(start, end, "PSEUDO.WHITESPACE", val, RegionClass.CODE, "pseudocode", is_whitespace=True))
            continue
        if kind == "COMMENT":
            raw_fragments.append(RawFragment(start, end, "PSEUDO.COMMENT", val, RegionClass.COMMENT, "pseudocode", is_comment=True))
            continue
        if kind == "UNKNOWN":
            raw_fragments.append(RawFragment(start, end, "PSEUDO.ERROR", val, RegionClass.UNCLASSIFIED, "pseudocode", is_error=True))
            errors.append(f"Unrecognized pseudocode token {val!r} at {start}..{end}")
            continue

        if kind == "WORD":
            upper = val.upper()
            if upper in PSEUDO_KEYWORDS and (val.isupper() or val.lower() in {"if", "else", "for", "while", "return", "and", "or", "not", "in", "to"}):
                cat = CanonicalCategory.KEYWORD
            elif upper in PSEUDO_BOOL_NULL and (val.isupper() or val in {"True", "False", "None", "true", "false", "null", "nil"}):
                cat = CanonicalCategory.BOOLEAN_OR_NULL_LITERAL
            else:
                cat = CanonicalCategory.IDENTIFIER
        elif kind == "STRING":
            cat = CanonicalCategory.STRING_LITERAL
        elif kind == "NUMBER":
            cat = CanonicalCategory.NUMERIC_LITERAL
        elif kind == "OPERATOR":
            cat = CanonicalCategory.OPERATOR
        elif kind == "DELIMITER":
            cat = CanonicalCategory.DELIMITER
        else:
            errors.append(f"Unexpected pseudocode token kind {kind!r}")
            continue

        raw_fragments.append(RawFragment(start, end, f"PSEUDO.{cat.value}", val, RegionClass.CODE, "pseudocode"))
        canonical_tokens.append(
            CanonicalToken(
                category=cat,
                text=val,
                start=start,
                end=end,
                fragment_spans=(SourceSpan(start, end),),
                language="pseudocode",
                region=RegionClass.CODE,
            )
        )

    return tuple(raw_fragments), tuple(canonical_tokens), errors
