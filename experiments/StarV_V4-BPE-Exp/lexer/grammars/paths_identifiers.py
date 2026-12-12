"""Custom deterministic grammar for Paths, Operators, and Identifiers (paths_v1.0)."""

from __future__ import annotations

import re

from ..contracts import CanonicalCategory, CanonicalToken, RawFragment, RegionClass, SourceSpan

PATHS_GRAMMAR_VERSION = "paths_v1.0"

# Strict longest-match precedence:
# 1. WHITESPACE -> 2. URL -> 3. UNC_PATH -> 4. WINDOWS_PATH -> 5. POSIX_PATH
# -> 6. STRING -> 7. NUMBER -> 8. OPERATOR (maximal munch) -> 9. DOTTED_IDENTIFIER
# -> 10. IDENTIFIER -> 11. DELIMITER -> 12. UNKNOWN (fail closed)
_PATHS_TOKEN_RE = re.compile(
    r"(?P<WHITESPACE>\s+)"
    r"|(?P<URL>(?:https?|ftp|file)://[^\s<>\"'\)\]\},;]+)"
    r"|(?P<UNC_PATH>\\\\[A-Za-z0-9._-]+\\[^\s<>\"'\)\]\},;]*)"
    r"|(?P<WINDOWS_PATH>[A-Za-z]:(?:\\|/)[^\s<>\"'\)\]\},;]*)"
    r"|(?P<POSIX_PATH>(?:\.\.?/)?[A-Za-z0-9._~-]+(?:/[A-Za-z0-9._~-]+)+/?|/(?:[A-Za-z0-9._~-]+/)*[A-Za-z0-9._~-]+)"
    r'|(?P<STRING>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')'
    r"|(?P<NUMBER>0[xX][0-9A-Fa-f]+|0[bB][01]+|\d+(?:\.\d+)?)"
    r"|(?P<OPERATOR>===|!==|<<=|>>=|>>>|\?\?|\?\.\?|->|=>|::|\*\*|//|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|%=|[+\-*/%=<>!&|^~?])"
    r"|(?P<DOTTED_IDENTIFIER>[^\W\d_][\w]*(?:\.[^\W\d_][\w]*)+)"
    r"|(?P<IDENTIFIER>[^\W\d_][\w]*)"
    r"|(?P<DELIMITER>[()\[\]{},;:\\.])"
    r"|(?P<UNKNOWN>.)",
    re.UNICODE,
)


def _classify_identifier_subtype(val: str) -> str:
    if "." in val:
        return "DOTTED_IDENTIFIER"
    if "_" in val:
        return "SNAKE_CASE_IDENTIFIER"
    if any(c.isupper() for c in val[1:]) and any(c.islower() for c in val):
        return "CAMEL_CASE_IDENTIFIER"
    return "SIMPLE_IDENTIFIER"


def lex_paths_identifiers(source: str) -> tuple[tuple[RawFragment, ...], tuple[CanonicalToken, ...], list[str]]:
    """Lex Paths/Operators/Identifiers with strict precedence and fail-closed ambiguity checks."""
    raw_fragments: list[RawFragment] = []
    canonical_tokens: list[CanonicalToken] = []
    errors: list[str] = []

    for m in _PATHS_TOKEN_RE.finditer(source):
        kind = m.lastgroup
        start, end = m.start(), m.end()
        val = m.group()
        if kind == "WHITESPACE":
            raw_fragments.append(RawFragment(start, end, "PATHS.WHITESPACE", val, RegionClass.CODE, "paths_operators", is_whitespace=True))
            continue
        if kind == "UNKNOWN":
            raw_fragments.append(RawFragment(start, end, "PATHS.ERROR", val, RegionClass.UNCLASSIFIED, "paths_operators", is_error=True))
            errors.append(f"Ambiguous or unrecognized paths token {val!r} at {start}..{end}")
            continue

        subtype = None
        if kind in ("URL", "UNC_PATH", "WINDOWS_PATH", "POSIX_PATH"):
            cat = CanonicalCategory.OTHER_LANGUAGE_LITERAL
            subtype = kind
        elif kind == "STRING":
            cat = CanonicalCategory.STRING_LITERAL
        elif kind == "NUMBER":
            cat = CanonicalCategory.NUMERIC_LITERAL
        elif kind == "OPERATOR":
            cat = CanonicalCategory.OPERATOR
        elif kind in ("DOTTED_IDENTIFIER", "IDENTIFIER"):
            cat = CanonicalCategory.IDENTIFIER
            subtype = _classify_identifier_subtype(val)
        elif kind == "DELIMITER":
            cat = CanonicalCategory.DELIMITER
        else:
            errors.append(f"Unexpected paths token kind {kind!r}")
            continue

        raw_fragments.append(RawFragment(start, end, f"PATHS.{subtype or cat.value}", val, RegionClass.CODE, "paths_operators"))
        canonical_tokens.append(
            CanonicalToken(
                category=cat,
                text=val,
                start=start,
                end=end,
                fragment_spans=(SourceSpan(start, end),),
                language="paths_operators",
                region=RegionClass.CODE,
                subtype=subtype,
            )
        )

    return tuple(raw_fragments), tuple(canonical_tokens), errors
