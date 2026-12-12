"""Stage 5 source classification, embedded-language isolation, and shell transcript engine."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace

from ..adapters import lex_pygments_raw
from ..contracts import CanonicalToken, RawFragment, RegionClass, SourceSpan

CLASSIFICATION_VERSION = "1.0.0"

_PROMPT_RE = re.compile(r"^(?:PS(?:\s+[^>\r\n]+)?\s*>|[A-Za-z]:\\[^>\r\n]*>|\$\s)")


def count_prose_words(text: str) -> int:
    """Count whitespace-delimited lexical words excluding empty and punctuation-only tokens."""
    count = 0
    for item in text.split():
        if any(unicodedata.category(ch)[0] in ("L", "N") for ch in item):
            count += 1
    return count


def classify_html_fragments(
    fragments: tuple[RawFragment, ...],
) -> tuple[tuple[RawFragment, ...], tuple[SourceSpan, ...], int]:
    """Partition HTML markup, body prose, comments, and embedded JS/CSS without double counting."""
    classified: list[RawFragment] = []
    prose_spans: list[SourceSpan] = []
    prose_words = 0

    in_script = False
    in_style = False
    in_open_tag: str | None = None
    saw_closing_slash = False

    for frag in fragments:
        rt = frag.raw_type
        txt = frag.text

        if frag.is_comment or rt.startswith("Token.Comment"):
            classified.append(replace(frag, region=RegionClass.COMMENT, is_comment=True))
            continue

        # Track HTML tag state to isolate embedded <script> and <style> regions cleanly
        if rt == "Token.Punctuation" and txt == "<":
            in_open_tag = ""
            saw_closing_slash = False
            classified.append(replace(frag, region=RegionClass.MARKUP, sub_language="html"))
            continue

        if in_open_tag is not None:
            if rt == "Token.Punctuation" and txt == "/":
                saw_closing_slash = True
            elif rt == "Token.Name.Tag":
                in_open_tag = txt.lower()
            elif rt == "Token.Punctuation" and txt == ">":
                tag_name = in_open_tag
                in_open_tag = None
                if tag_name == "script":
                    in_script = not saw_closing_slash
                elif tag_name == "style":
                    in_style = not saw_closing_slash
                saw_closing_slash = False
            classified.append(replace(frag, region=RegionClass.MARKUP, sub_language="html"))
            continue

        # Inside <script>...</script> -> embedded JavaScript (CODE)
        if in_script:
            classified.append(replace(frag, region=RegionClass.CODE, sub_language="javascript"))
            continue

        # Inside <style>...</style> -> embedded CSS (CODE)
        if in_style:
            classified.append(replace(frag, region=RegionClass.CODE, sub_language="css"))
            continue

        # Outside tags/scripts/styles: HTML body text is PROSE (non-whitespace) or whitespace gap
        if frag.is_whitespace or txt.strip() == "":
            classified.append(replace(frag, region=RegionClass.MARKUP, is_whitespace=True, sub_language="html"))
        elif rt == "Token.Text":
            classified.append(replace(frag, region=RegionClass.PROSE, sub_language="html"))
            prose_spans.append(SourceSpan(frag.start, frag.end))
            prose_words += count_prose_words(txt)
        else:
            classified.append(replace(frag, region=RegionClass.MARKUP, sub_language="html"))

    return tuple(classified), tuple(prose_spans), prose_words


def classify_structured_fragments(
    fragments: tuple[RawFragment, ...], language: str
) -> tuple[tuple[RawFragment, ...], tuple[SourceSpan, ...], int]:
    """Classify structured syntax tokens vs embedded multi-word natural-language prose."""
    classified: list[RawFragment] = []
    prose_spans: list[SourceSpan] = []
    prose_words = 0

    i = 0
    n = len(fragments)
    while i < n:
        frag = fragments[i]
        if frag.is_comment:
            classified.append(replace(frag, region=RegionClass.COMMENT))
            i += 1
            continue

        # Coalesce contiguous XML plain-text/whitespace runs between tags so multi-word prose is caught cleanly
        if language == "xml" and frag.raw_type == "Token.Text":
            j = i + 1
            run_frags = [frag]
            while j < n and fragments[j].raw_type in ("Token.Text", "Token.Text.Whitespace"):
                run_frags.append(fragments[j])
                j += 1
            run_text = "".join(f.text for f in run_frags)
            words = count_prose_words(run_text)
            if words >= 2:
                for rf in run_frags:
                    if rf.is_whitespace or rf.text.strip() == "":
                        classified.append(replace(rf, region=RegionClass.PROSE, is_whitespace=True, sub_language="xml"))
                    else:
                        classified.append(replace(rf, region=RegionClass.PROSE, sub_language="xml"))
                prose_spans.append(SourceSpan(run_frags[0].start, run_frags[-1].end))
                prose_words += words
            else:
                for rf in run_frags:
                    classified.append(replace(rf, region=RegionClass.STRUCTURED_DATA, sub_language="xml"))
            i = j
            continue

        if frag.is_whitespace:
            classified.append(replace(frag, region=RegionClass.STRUCTURED_DATA))
        else:
            classified.append(replace(frag, region=RegionClass.STRUCTURED_DATA, sub_language=language))
        i += 1

    return tuple(classified), tuple(prose_spans), prose_words


def lex_shell_with_transcript_separation(
    source: str, language: str, dialect: str | None = None, *, transcript_mode: bool = False
) -> tuple[str, tuple[RawFragment, ...]]:
    """Preprocess shell prompts & terminal output before invoking Bash/PowerShell/Batch lexers."""
    if not transcript_mode:
        return lex_pygments_raw(source, language, dialect)

    all_fragments: list[RawFragment] = []
    cursor = 0
    saw_prompt_command = False
    lexer_used = f"pygments_{language}_transcript_guarded"

    for line in source.splitlines(keepends=True):
        m = _PROMPT_RE.match(line)
        if m:
            saw_prompt_command = True
            p_end = m.end()
            # Keep trailing space between prompt token and command outside CODE count
            while p_end < len(line) and line[p_end] in (" ", "\t"):
                p_end += 1
            all_fragments.append(
                RawFragment(
                    start=cursor,
                    end=cursor + p_end,
                    raw_type="SHELL.PROMPT",
                    text=line[:p_end],
                    region=RegionClass.TERMINAL_OUTPUT,
                    sub_language=language,
                )
            )
            cmd_part = line[p_end:]
            if cmd_part:
                lex_name, sub_frags = lex_pygments_raw(cmd_part, language, dialect)
                lexer_used = f"{lex_name}+transcript_guard"
                for sf in sub_frags:
                    all_fragments.append(
                        replace(sf, start=cursor + p_end + sf.start, end=cursor + p_end + sf.end)
                    )
        elif saw_prompt_command:
            # Output / stderr line following an interactive prompt command
            all_fragments.append(
                RawFragment(
                    start=cursor,
                    end=cursor + len(line),
                    raw_type="SHELL.TERMINAL_OUTPUT",
                    text=line,
                    region=RegionClass.TERMINAL_OUTPUT,
                    sub_language=language,
                )
            )
        else:
            lex_name, sub_frags = lex_pygments_raw(line, language, dialect)
            lexer_used = f"{lex_name}+transcript_guard"
            for sf in sub_frags:
                all_fragments.append(
                    replace(sf, start=cursor + sf.start, end=cursor + sf.end)
                )
        cursor += len(line)

    return lexer_used, tuple(all_fragments)
