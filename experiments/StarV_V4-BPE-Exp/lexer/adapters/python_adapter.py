"""CPython 3.12.9 stdlib tokenize adapter with Pygments PythonLexer incomplete fallback."""

from __future__ import annotations

import io
import tokenize
from dataclasses import dataclass

import pygments.lexers
from pygments.token import Token

from ..contracts import RawFragment, RegionClass


@dataclass(frozen=True, slots=True)
class PythonRawLexResult:
    """Raw ordered span sequence from Python stdlib tokenize or Pygments fallback."""

    fragments: tuple[RawFragment, ...]
    lexer_name: str
    used_fallback: bool
    syntax_complete: bool
    error_message: str | None = None


def _line_offsets(source: str) -> list[int]:
    """Compute exact 0-based start character index for each 1-based line."""
    starts = [0]
    for line in source.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    return starts


def _to_char_offset(line_starts: list[int], pos: tuple[int, int]) -> int:
    lineno, col = pos
    if lineno <= 0:
        return 0
    idx = min(lineno - 1, len(line_starts) - 1)
    return line_starts[idx] + col


def _lex_with_stdlib(source: str) -> PythonRawLexResult:
    line_starts = _line_offsets(source)
    fragments: list[RawFragment] = []
    cursor = 0
    src_len = len(source)
    in_fstring_escaped_brace = False

    raw_toks = list(tokenize.generate_tokens(io.StringIO(source).readline))
    for idx, tok in enumerate(raw_toks):
        if tok.type in (tokenize.ENDMARKER, tokenize.ENCODING):
            continue
        start = min(_to_char_offset(line_starts, tok.start), src_len)
        end = min(_to_char_offset(line_starts, tok.end), src_len)
        if start > cursor:
            gap = source[cursor:start]
            is_esc_brace = (
                gap in ("{", "}")
                and fragments
                and fragments[-1].raw_type == "STDLIB.FSTRING_MIDDLE"
            )
            if is_esc_brace:
                fragments.append(
                    RawFragment(
                        start=cursor,
                        end=start,
                        raw_type="STDLIB.FSTRING_MIDDLE",
                        text=gap,
                        region=RegionClass.CODE,
                        sub_language="python",
                    )
                )
            else:
                fragments.append(
                    RawFragment(
                        start=cursor,
                        end=start,
                        raw_type="GAP_WHITESPACE" if gap.strip() == "" else "GAP_SOURCE",
                        text=gap,
                        region=RegionClass.CODE,
                        sub_language="python",
                        is_whitespace=(gap.strip() == ""),
                    )
                )
            cursor = start
        if tok.type in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
            if end > start:
                txt = source[start:end]
                fragments.append(
                    RawFragment(
                        start=start,
                        end=end,
                        raw_type=tokenize.tok_name[tok.type],
                        text=txt,
                        region=RegionClass.CODE,
                        sub_language="python",
                        is_whitespace=(txt.strip() == ""),
                    )
                )
                cursor = end
            continue
        if end < start:
            raise ValueError(f"Non-monotonic tokenize span {start}..{end}")
        if end == start:
            continue

        raw_name = tokenize.tok_name[tok.type]
        txt = source[start:end]
        is_comment = tok.type == tokenize.COMMENT
        region = RegionClass.COMMENT if is_comment else RegionClass.CODE
        fragments.append(
            RawFragment(
                start=start,
                end=end,
                raw_type=f"STDLIB.{raw_name}",
                text=txt,
                region=region,
                sub_language="python",
                is_comment=is_comment,
                is_whitespace=(not is_comment and tok.type != tokenize.FSTRING_MIDDLE and txt.strip() == ""),
            )
        )
        cursor = end

    if cursor < src_len:
        tail = source[cursor:]
        fragments.append(
            RawFragment(
                start=cursor,
                end=src_len,
                raw_type="GAP_WHITESPACE" if tail.strip() == "" else "GAP_SOURCE",
                text=tail,
                region=RegionClass.CODE,
                sub_language="python",
                is_whitespace=(tail.strip() == ""),
            )
        )
    return PythonRawLexResult(
        fragments=tuple(fragments),
        lexer_name="cpython_3.12.9_tokenize",
        used_fallback=False,
        syntax_complete=True,
    )


def lex_python_raw(source: str, *, force_fallback: bool = False) -> PythonRawLexResult:
    """Lex Python using stdlib tokenize for valid input, or Pygments PythonLexer for incomplete input."""
    if not force_fallback:
        try:
            return _lex_with_stdlib(source)
        except (tokenize.TokenError, IndentationError) as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            raise RuntimeError(f"Unexpected stdlib tokenize failure: {exc}") from exc
    else:
        err_msg = "forced_pygments_fallback"

    py_lex = pygments.lexers.get_lexer_by_name("python", stripnl=False, ensurenl=False)
    fragments: list[RawFragment] = []
    for idx, ttype, val in py_lex.get_tokens_unprocessed(source):
        if not val:
            continue
        is_comment = ttype in Token.Comment
        is_ws = (ttype in Token.Text.Whitespace) or (not is_comment and ttype in Token.Text and val.strip() == "")
        is_err = ttype in Token.Error
        region = RegionClass.COMMENT if is_comment else RegionClass.CODE
        fragments.append(
            RawFragment(
                start=idx,
                end=idx + len(val),
                raw_type=str(ttype),
                text=val,
                region=region,
                sub_language="python",
                is_comment=is_comment,
                is_whitespace=is_ws,
                is_error=is_err,
            )
        )
    return PythonRawLexResult(
        fragments=tuple(fragments),
        lexer_name="pygments_PythonLexer_fallback",
        used_fallback=True,
        syntax_complete=False,
        error_message=err_msg,
    )
