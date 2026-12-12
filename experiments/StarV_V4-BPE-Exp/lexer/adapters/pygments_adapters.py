"""Parameterized Pygments 2.21.0 adapters for 15 approved non-Python languages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pygments.lexers
from pygments.token import Token

from ..contracts import RawFragment, RegionClass

FORBIDDEN_SESSION_LEXERS = frozenset(
    {"SqliteConsoleLexer", "BashSessionLexer", "MSDOSSessionLexer"}
)
SUPPORTED_SQL_DIALECTS = frozenset({"ansi", "sqlite", "tsql", "plpgsql"})


@dataclass(frozen=True, slots=True)
class PygmentsAdapterSpec:
    language: str
    pygments_name: str
    default_region: RegionClass
    requires_dialect: bool = False
    supported_dialects: frozenset[str] = frozenset()


ADAPTER_SPECS: dict[str, PygmentsAdapterSpec] = {
    "c": PygmentsAdapterSpec("c", "c", RegionClass.CODE),
    "cpp": PygmentsAdapterSpec("cpp", "cpp", RegionClass.CODE),
    "java": PygmentsAdapterSpec("java", "java", RegionClass.CODE),
    "javascript": PygmentsAdapterSpec("javascript", "javascript", RegionClass.CODE),
    "html": PygmentsAdapterSpec("html", "html", RegionClass.MARKUP),
    "css": PygmentsAdapterSpec("css", "css", RegionClass.CODE),
    "sql": PygmentsAdapterSpec(
        "sql", "sql", RegionClass.CODE, requires_dialect=True, supported_dialects=SUPPORTED_SQL_DIALECTS
    ),
    "json": PygmentsAdapterSpec("json", "json", RegionClass.STRUCTURED_DATA),
    "xml": PygmentsAdapterSpec("xml", "xml", RegionClass.STRUCTURED_DATA),
    "ini": PygmentsAdapterSpec("ini", "ini", RegionClass.STRUCTURED_DATA),
    "toml": PygmentsAdapterSpec("toml", "toml", RegionClass.STRUCTURED_DATA),
    "yaml": PygmentsAdapterSpec("yaml", "yaml", RegionClass.STRUCTURED_DATA),
    "bash": PygmentsAdapterSpec("bash", "bash", RegionClass.CODE),
    "powershell": PygmentsAdapterSpec("powershell", "powershell", RegionClass.CODE),
    "batch": PygmentsAdapterSpec("batch", "batch", RegionClass.CODE),
}


class UnsupportedDialectError(ValueError):
    """Raised fail-closed when a SQL or language dialect is missing or unsupported."""


def validate_language_dialect(language: str, dialect: Optional[str]) -> Optional[str]:
    """Ensure SQL has an approved explicit dialect and fail closed on unknown dialects."""
    spec = ADAPTER_SPECS.get(language)
    if spec is None:
        raise UnsupportedDialectError(f"Unsupported adapter language: {language!r}")
    if spec.requires_dialect:
        if not dialect or dialect not in spec.supported_dialects:
            raise UnsupportedDialectError(
                f"Dialect {dialect!r} is missing or unsupported for {language!r}; "
                f"allowed={sorted(spec.supported_dialects)}"
            )
    elif dialect is not None and dialect not in (language, "default"):
        raise UnsupportedDialectError(f"Unexpected dialect {dialect!r} for {language!r}")
    return dialect


def _is_whitespace_token(language: str, ttype: object, val: str) -> bool:
    """Exclude only actual whitespace fragments; preserve non-whitespace BashLexer Token.Text."""
    if ttype in Token.Text.Whitespace:
        return True
    if ttype in Token.Text and val.strip() == "":
        return True
    if val.strip() == "" and ttype not in Token.Literal.String and ttype not in Token.Comment:
        return True
    return False


def lex_pygments_raw(
    source: str, language: str, dialect: Optional[str] = None
) -> tuple[str, tuple[RawFragment, ...]]:
    """Run pinned Pygments adapter with exact source offsets and no session lexers."""
    validate_language_dialect(language, dialect)
    spec = ADAPTER_SPECS[language]
    lex = pygments.lexers.get_lexer_by_name(spec.pygments_name, stripnl=False, ensurenl=False)
    lex_cls_name = lex.__class__.__name__
    if lex_cls_name in FORBIDDEN_SESSION_LEXERS:
        raise RuntimeError(f"Forbidden offset-incompatible lexer selected: {lex_cls_name}")

    fragments: list[RawFragment] = []
    for idx, ttype, val in lex.get_tokens_unprocessed(source):
        if not val:
            continue
        if source[idx : idx + len(val)] != val:
            raise RuntimeError(
                f"Source-offset mismatch in {lex_cls_name} at {idx}..{idx + len(val)}: "
                f"{source[idx : idx + len(val)]!r} != {val!r}"
            )
        is_comment = ttype in Token.Comment
        is_ws = (not is_comment) and _is_whitespace_token(language, ttype, val)
        is_err = ttype in Token.Error
        region = RegionClass.COMMENT if is_comment else spec.default_region
        fragments.append(
            RawFragment(
                start=idx,
                end=idx + len(val),
                raw_type=str(ttype),
                text=val,
                region=region,
                sub_language=language,
                is_comment=is_comment,
                is_whitespace=is_ws,
                is_error=is_err,
            )
        )
    return f"pygments_{lex_cls_name}", tuple(fragments)
