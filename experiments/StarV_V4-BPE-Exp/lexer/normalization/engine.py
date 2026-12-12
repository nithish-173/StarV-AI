"""Stage 4 canonical normalization engine."""

from __future__ import annotations

from dataclasses import replace

from ..contracts import (
    ELIGIBLE_COUNTING_REGIONS,
    CanonicalCategory,
    CanonicalToken,
    RawFragment,
    RegionClass,
    SourceSpan,
    ValidationStatus,
)

NORMALIZATION_VERSION = "1.3.0"

# Multi-character operators allowed to merge via maximal-munch when adjacent in source (start == prev.end).
_LANG_MULTI_OPS: dict[str, frozenset[str]] = {
    "python": frozenset({"**=", "//=", ">>=", "<<=", "**", "//", "==", "!=", "<=", ">=", "->", ":=", "+=", "-=", "*=", "/=", "%=", "@=", "&=", "|=", "^=", "<<", ">>"}),
    "c": frozenset({"<<=", ">>=", "->*", "->", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="}),
    "cpp": frozenset({"<<=", ">>=", "->*", "<=>", "::", ".*", "->", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="}),
    "java": frozenset({">>>=", "<<=", ">>=", ">>>", "::", "->", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="}),
    "javascript": frozenset({"===", "!==", ">>>=", "<<=", ">>=", "**=", "&&=", "||=", "??=", ">>>", "**", "=>", "??", "?.", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="}),
    "sql": frozenset({"<>", "<=", ">=", "!=", "::", "||", "->", "->>", "+=", "-=", "*=", "/="}),
    "bash": frozenset({"&&", "||", ";;", ";&", ";;&", "<<-", "<<", ">>", "<=", ">=", "==", "!=", "=~", "|&", "+="}),
    "powershell": frozenset({"-eq", "-ne", "-gt", "-ge", "-lt", "-le", "+=", "-=", "*=", "/=", "%=", "::", ".."}),
    "batch": frozenset({"&&", "||", ">>", "=="}),
    "css": frozenset({"::", ">=", "<="}),
}

_DELIMITER_CHARS = frozenset("()[]{},;")
_XML_TAG_CHARS = frozenset("<>/=")
_BOOL_NULL_WORDS = frozenset({"true", "false", "null", "True", "False", "None", "TRUE", "FALSE", "NULL", "nil", "NIL"})
_PY_KEYWORDS = frozenset({
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
    "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
    "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise",
    "return", "try", "while", "with", "yield", "match", "case", "type",
})


def _merge_adjacent_spans(spans: list[SourceSpan]) -> tuple[SourceSpan, ...]:
    """Collapse directly contiguous SourceSpan objects [a, b), [b, c) into [a, c) cleanly."""
    if not spans:
        return ()
    merged = [spans[0]]
    for sp in spans[1:]:
        if sp.start == merged[-1].end:
            merged[-1] = SourceSpan(merged[-1].start, sp.end)
        else:
            merged.append(sp)
    return tuple(merged)


def _split_delimiter_chars(frag: RawFragment, chars_to_split: frozenset[str] = _DELIMITER_CHARS) -> list[RawFragment]:
    """Split contiguous structural delimiter sequences (e.g. '[]}', ';)') into 1-char fragments."""
    if len(frag.text) <= 1:
        return [frag]
    if all(ch in chars_to_split for ch in frag.text):
        return [
            RawFragment(
                start=frag.start + idx,
                end=frag.start + idx + 1,
                raw_type="Token.Punctuation",
                text=ch,
                region=frag.region,
                sub_language=frag.sub_language,
            )
            for idx, ch in enumerate(frag.text)
        ]
    return [frag]


def _expand_xml_or_ini_fragment(frag: RawFragment) -> list[RawFragment]:
    """Normalize Pygments XmlLexer/IniLexer glued tag/section fragments cleanly."""
    lang = frag.sub_language
    txt = frag.text
    if lang == "ini" and frag.raw_type == "Token.Keyword" and txt.startswith("[") and txt.endswith("]") and len(txt) >= 3:
        return [
            RawFragment(frag.start, frag.start + 1, "Token.Punctuation", "[", frag.region, "ini"),
            RawFragment(frag.start + 1, frag.end - 1, "Token.Name", txt[1:-1], frag.region, "ini"),
            RawFragment(frag.end - 1, frag.end, "Token.Punctuation", "]", frag.region, "ini"),
        ]
    if lang == "xml":
        if frag.raw_type == "Token.Name.Tag":
            # Handles '<data', '</data>', '<data>', '>'
            out: list[RawFragment] = []
            pos = 0
            while pos < len(txt):
                ch = txt[pos]
                if ch in _XML_TAG_CHARS:
                    out.append(RawFragment(frag.start + pos, frag.start + pos + 1, "Token.Punctuation", ch, frag.region, "xml"))
                    pos += 1
                else:
                    end_pos = pos
                    while end_pos < len(txt) and txt[end_pos] not in _XML_TAG_CHARS:
                        end_pos += 1
                    out.append(RawFragment(frag.start + pos, frag.start + end_pos, "Token.Name.TagName", txt[pos:end_pos], frag.region, "xml"))
                    pos = end_pos
            return out
        if frag.raw_type == "Token.Name.Attribute" and txt.endswith("=") and len(txt) > 1:
            return [
                RawFragment(frag.start, frag.end - 1, "Token.Name.Attribute", txt[:-1], frag.region, "xml"),
                RawFragment(frag.end - 1, frag.end, "Token.Operator", "=", frag.region, "xml"),
            ]
    return [frag]


def _normalize_python(
    fragments: tuple[RawFragment, ...], used_fallback: bool
) -> tuple[ValidationStatus, tuple[CanonicalToken, ...], list[str]]:
    """Unify stdlib tokenize and Pygments PythonLexer fragments into identical canonical tokens."""
    out: list[CanonicalToken] = []
    errors: list[str] = []

    # Check for lexical/syntax errors emitted cleanly
    for f in fragments:
        if f.is_error:
            errors.append(f"Python lexical error at {f.start}..{f.end}: {f.text!r}")
            return ValidationStatus.INVALID_INPUT, (), errors

    # Filter whitespace/comments while tracking contiguous source
    eligible = [f for f in fragments if (not f.is_whitespace) and (not f.is_comment) and (f.region in ELIGIBLE_COUNTING_REGIONS)]

    if not used_fallback:
        # CPython 3.12.9 stdlib tokenize path
        i = 0
        fstr_expr_stack: list[int] = []  # Per active f-string level: 0 = literal text mode, >=1 = interpolation brace depth
        while i < len(eligible):
            f = eligible[i]
            rt = f.raw_type

            if rt == "STDLIB.FSTRING_START":
                fstr_expr_stack.append(0)
                out.append(CanonicalToken(CanonicalCategory.TEMPLATE_OR_FSTRING_BOUNDARY, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python", subtype="FSTRING_START"))
                i += 1
                continue

            if rt == "STDLIB.FSTRING_END":
                if fstr_expr_stack:
                    fstr_expr_stack.pop()
                out.append(CanonicalToken(CanonicalCategory.TEMPLATE_OR_FSTRING_BOUNDARY, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python", subtype="FSTRING_END"))
                i += 1
                continue

            if rt == "STDLIB.FSTRING_MIDDLE":
                spans = [SourceSpan(f.start, f.end)]
                start_pos, end_pos = f.start, f.end
                j = i + 1
                while j < len(eligible) and eligible[j].raw_type == "STDLIB.FSTRING_MIDDLE":
                    spans.append(SourceSpan(eligible[j].start, eligible[j].end))
                    end_pos = eligible[j].end
                    j += 1
                text_val = "".join(eligible[k].text for k in range(i, j))
                if text_val:
                    out.append(CanonicalToken(CanonicalCategory.STRING_LITERAL, text_val, start_pos, end_pos, _merge_adjacent_spans(spans), "python", subtype="FSTRING_TEXT"))
                i = j
                continue

            if fstr_expr_stack and rt == "STDLIB.OP" and f.text == "{":
                if fstr_expr_stack[-1] == 0:
                    fstr_expr_stack[-1] = 1
                    out.append(CanonicalToken(CanonicalCategory.INTERPOLATION_BOUNDARY, "{", f.start, f.end, (SourceSpan(f.start, f.end),), "python", subtype="INTERPOLATION_OPEN"))
                    i += 1
                    continue
                else:
                    fstr_expr_stack[-1] += 1

            if fstr_expr_stack and rt == "STDLIB.OP" and f.text == "}":
                if fstr_expr_stack[-1] > 0:
                    fstr_expr_stack[-1] -= 1
                    if fstr_expr_stack[-1] == 0:
                        out.append(CanonicalToken(CanonicalCategory.INTERPOLATION_BOUNDARY, "}", f.start, f.end, (SourceSpan(f.start, f.end),), "python", subtype="INTERPOLATION_CLOSE"))
                        i += 1
                        continue

            if rt == "STDLIB.STRING":
                out.append(CanonicalToken(CanonicalCategory.STRING_LITERAL, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python"))
            elif rt == "STDLIB.NUMBER":
                out.append(CanonicalToken(CanonicalCategory.NUMERIC_LITERAL, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python"))
            elif rt == "STDLIB.NAME":
                if f.text in ("True", "False", "None"):
                    cat = CanonicalCategory.BOOLEAN_OR_NULL_LITERAL
                elif f.text in _PY_KEYWORDS:
                    cat = CanonicalCategory.KEYWORD
                else:
                    cat = CanonicalCategory.IDENTIFIER
                out.append(CanonicalToken(cat, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python"))
            elif rt == "STDLIB.OP":
                cat = CanonicalCategory.DELIMITER if f.text in _DELIMITER_CHARS else CanonicalCategory.OPERATOR
                out.append(CanonicalToken(cat, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python"))
            else:
                out.append(CanonicalToken(CanonicalCategory.OTHER_LANGUAGE_LITERAL, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python"))
            i += 1

        if fstr_expr_stack:
            return ValidationStatus.INVALID_INPUT, tuple(out), ["Unclosed Python f-string"]
        return ValidationStatus.PASS, tuple(out), []

    # Pygments PythonLexer fallback path (handles incomplete syntax fragments cleanly, matching stdlib canonical forms)
    i = 0
    fstr_quote_stack: list[str] = []
    expr_depth_stack: list[int] = []
    while i < len(eligible):
        f = eligible[i]
        rt = f.raw_type

        # Check for Affix ('f', 'r', 'b', 'rf', etc.) immediately followed by String quote
        if rt == "Token.Literal.String.Affix" and i + 1 < len(eligible) and eligible[i + 1].raw_type.startswith("Token.Literal.String"):
            nxt = eligible[i + 1]
            if f.end == nxt.start and ("f" in f.text.lower()):
                # Opening of an f-string: combine affix + opening quote(s) e.g. 'f"' or "f'" or 'f"""'
                start_tok = f.text + nxt.text
                fstr_quote_stack.append(nxt.text)
                expr_depth_stack.append(0)
                out.append(
                    CanonicalToken(
                        CanonicalCategory.TEMPLATE_OR_FSTRING_BOUNDARY,
                        start_tok,
                        f.start,
                        nxt.end,
                        _merge_adjacent_spans([SourceSpan(f.start, f.end), SourceSpan(nxt.start, nxt.end)]),
                        "python",
                        subtype="FSTRING_START",
                    )
                )
                i += 2
                continue
            # Otherwise non-f string affix (r"...", b"...", u"...") -> coalesce full literal!

        # Closing quote of active f-string
        if fstr_quote_stack and expr_depth_stack[-1] == 0 and rt in ("Token.Literal.String.Double", "Token.Literal.String.Single") and f.text == fstr_quote_stack[-1]:
            fstr_quote_stack.pop()
            expr_depth_stack.pop()
            out.append(CanonicalToken(CanonicalCategory.TEMPLATE_OR_FSTRING_BOUNDARY, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python", subtype="FSTRING_END"))
            i += 1
            continue

        # Inside f-string literal body
        if fstr_quote_stack and expr_depth_stack[-1] == 0:
            if rt == "Token.Literal.String.Interpol" and f.text == "{":
                expr_depth_stack[-1] = 1
                out.append(CanonicalToken(CanonicalCategory.INTERPOLATION_BOUNDARY, "{", f.start, f.end, (SourceSpan(f.start, f.end),), "python", subtype="INTERPOLATION_OPEN"))
                i += 1
                continue
            if rt.startswith("Token.Literal.String"):
                # Coalesce literal text + escapes inside f-string body until Interpol '{' or closing quote
                spans = [SourceSpan(f.start, f.end)]
                start_pos, end_pos = f.start, f.end
                pieces = [f.text]
                j = i + 1
                q = fstr_quote_stack[-1]
                while j < len(eligible):
                    nf = eligible[j]
                    if nf.start != end_pos:
                        break
                    if nf.raw_type == "Token.Literal.String.Interpol":
                        break
                    if nf.raw_type in ("Token.Literal.String.Double", "Token.Literal.String.Single") and nf.text == q:
                        break
                    if not nf.raw_type.startswith("Token.Literal.String"):
                        break
                    spans.append(SourceSpan(nf.start, nf.end))
                    pieces.append(nf.text)
                    end_pos = nf.end
                    j += 1
                txt_val = "".join(pieces)
                if txt_val:
                    out.append(CanonicalToken(CanonicalCategory.STRING_LITERAL, txt_val, start_pos, end_pos, _merge_adjacent_spans(spans), "python", subtype="FSTRING_TEXT"))
                i = j
                continue

        # Inside f-string interpolation expression
        if fstr_quote_stack and expr_depth_stack[-1] > 0:
            if rt == "Token.Literal.String.Interpol" and f.text == "}":
                expr_depth_stack[-1] -= 1
                if expr_depth_stack[-1] == 0:
                    out.append(CanonicalToken(CanonicalCategory.INTERPOLATION_BOUNDARY, "}", f.start, f.end, (SourceSpan(f.start, f.end),), "python", subtype="INTERPOLATION_CLOSE"))
                    i += 1
                    continue
            elif rt == "Token.Literal.String.Interpol" and f.text.startswith("!") and ":" in f.text:
                # Conversion '!r:' emitted as single Interpol fragment by Pygments
                pos = f.start
                for ch in f.text:
                    cat = CanonicalCategory.IDENTIFIER if ch.isalpha() else CanonicalCategory.OPERATOR
                    out.append(CanonicalToken(cat, ch, pos, pos + 1, (SourceSpan(pos, pos + 1),), "python"))
                    pos += 1
                i += 1
                continue
            elif rt == "Token.Punctuation" and f.text == "{":
                expr_depth_stack[-1] += 1
            elif rt == "Token.Punctuation" and f.text == "}":
                expr_depth_stack[-1] -= 1

        # Regular non-interpolated Python string literal coalescing
        if rt.startswith("Token.Literal.String") and rt != "Token.Literal.String.Interpol":
            spans = [SourceSpan(f.start, f.end)]
            start_pos, end_pos = f.start, f.end
            pieces = [f.text]
            open_quote: str | None = f.text if rt != "Token.Literal.String.Affix" else None
            seen_body_or_close = False
            j = i + 1
            while j < len(eligible):
                nf = eligible[j]
                if nf.start != end_pos:
                    break
                if not nf.raw_type.startswith("Token.Literal.String") or nf.raw_type == "Token.Literal.String.Interpol":
                    break
                spans.append(SourceSpan(nf.start, nf.end))
                pieces.append(nf.text)
                end_pos = nf.end
                j += 1
                if open_quote is None:
                    open_quote = nf.text
                elif nf.text == open_quote and seen_body_or_close:
                    break
                elif nf.text == open_quote and len(pieces) >= (3 if rt == "Token.Literal.String.Affix" else 2):
                    break
                else:
                    seen_body_or_close = True
            full_s = "".join(pieces)
            valid_end = bool(open_quote and len(full_s) >= len(open_quote) * 2 and full_s.endswith(open_quote))
            if not valid_end:
                return ValidationStatus.INVALID_INPUT, tuple(out), [f"Incomplete Python string literal: {full_s!r}"]
            out.append(CanonicalToken(CanonicalCategory.STRING_LITERAL, full_s, start_pos, end_pos, _merge_adjacent_spans(spans), "python"))
            i = j
            continue

        # Ordinary Python tokens
        if rt.startswith("Token.Literal.Number"):
            out.append(CanonicalToken(CanonicalCategory.NUMERIC_LITERAL, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python"))
        elif rt == "Token.Keyword.Constant" or f.text in ("True", "False", "None"):
            out.append(CanonicalToken(CanonicalCategory.BOOLEAN_OR_NULL_LITERAL, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python"))
        elif rt.startswith("Token.Keyword"):
            out.append(CanonicalToken(CanonicalCategory.KEYWORD, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python"))
        elif rt.startswith("Token.Name"):
            out.append(CanonicalToken(CanonicalCategory.IDENTIFIER, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python"))
        elif rt == "Token.Operator" or rt == "Token.Operator.Word":
            cat = CanonicalCategory.KEYWORD if rt == "Token.Operator.Word" else CanonicalCategory.OPERATOR
            out.append(CanonicalToken(cat, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python"))
        elif rt.startswith("Token.Punctuation"):
            for sp_f in _split_delimiter_chars(f):
                cat = CanonicalCategory.DELIMITER if sp_f.text in _DELIMITER_CHARS else CanonicalCategory.OPERATOR
                out.append(CanonicalToken(cat, sp_f.text, sp_f.start, sp_f.end, (SourceSpan(sp_f.start, sp_f.end),), "python"))
        else:
            out.append(CanonicalToken(CanonicalCategory.OTHER_LANGUAGE_LITERAL, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "python"))
        i += 1

    if fstr_quote_stack:
        return ValidationStatus.INVALID_INPUT, tuple(out), ["Unclosed Python f-string in fallback"]
    return ValidationStatus.PASS, tuple(out), []


def normalize_pygments_stream(
    fragments: tuple[RawFragment, ...], primary_language: str
) -> tuple[ValidationStatus, tuple[CanonicalToken, ...], list[str]]:
    """Normalize any non-Python Pygments stream into canonical P1 V1.3 tokens."""
    for f in fragments:
        if f.is_error:
            return ValidationStatus.INVALID_INPUT, (), [f"Lexical error fragment at {f.start}..{f.end}: {f.text!r}"]

    eligible: list[RawFragment] = []
    for f in fragments:
        if f.is_whitespace or f.is_comment or f.region not in ELIGIBLE_COUNTING_REGIONS:
            continue
        for expanded in _expand_xml_or_ini_fragment(f):
            lang = expanded.sub_language or primary_language
            if expanded.raw_type.startswith("Token.Punctuation") or (lang == "yaml" and expanded.raw_type == "Token.Punctuation.Indicator"):
                eligible.extend(_split_delimiter_chars(expanded))
            else:
                eligible.append(expanded)

    out: list[CanonicalToken] = []
    js_tmpl_stack: list[int] = []  # depth of {} interpolation per active JS template backtick
    i = 0
    while i < len(eligible):
        f = eligible[i]
        lang = f.sub_language or primary_language
        rt = f.raw_type

        # 1. JavaScript template literal normalization (`...${...}...`)
        if lang == "javascript":
            if rt == "Token.Literal.String.Backtick" and f.text == "`":
                if not js_tmpl_stack or js_tmpl_stack[-1] > 0:
                    js_tmpl_stack.append(0)
                    subtype = "TEMPLATE_START"
                else:
                    js_tmpl_stack.pop()
                    subtype = "TEMPLATE_END"
                out.append(CanonicalToken(CanonicalCategory.TEMPLATE_OR_FSTRING_BOUNDARY, "`", f.start, f.end, (SourceSpan(f.start, f.end),), "javascript", f.region, subtype=subtype))
                i += 1
                continue
            if js_tmpl_stack and js_tmpl_stack[-1] == 0:
                if rt == "Token.Literal.String.Interpol" and f.text == "${":
                    js_tmpl_stack[-1] = 1
                    out.append(CanonicalToken(CanonicalCategory.INTERPOLATION_BOUNDARY, "${", f.start, f.end, (SourceSpan(f.start, f.end),), "javascript", f.region, subtype="INTERPOLATION_OPEN"))
                    i += 1
                    continue
                if rt == "Token.Literal.String.Backtick":
                    spans = [SourceSpan(f.start, f.end)]
                    start_pos, end_pos = f.start, f.end
                    pieces = [f.text]
                    j = i + 1
                    while j < len(eligible):
                        nf = eligible[j]
                        if nf.start != end_pos or nf.raw_type != "Token.Literal.String.Backtick" or nf.text == "`":
                            break
                        spans.append(SourceSpan(nf.start, nf.end))
                        pieces.append(nf.text)
                        end_pos = nf.end
                        j += 1
                    txt_val = "".join(pieces)
                    if txt_val:
                        out.append(CanonicalToken(CanonicalCategory.STRING_LITERAL, txt_val, start_pos, end_pos, tuple(spans), "javascript", f.region, subtype="TEMPLATE_TEXT"))
                    i = j
                    continue
            if js_tmpl_stack and js_tmpl_stack[-1] > 0:
                if rt == "Token.Literal.String.Interpol" and f.text == "}":
                    js_tmpl_stack[-1] -= 1
                    if js_tmpl_stack[-1] == 0:
                        out.append(CanonicalToken(CanonicalCategory.INTERPOLATION_BOUNDARY, "}", f.start, f.end, (SourceSpan(f.start, f.end),), "javascript", f.region, subtype="INTERPOLATION_CLOSE"))
                        i += 1
                        continue
                elif rt == "Token.Punctuation" and f.text == "{":
                    js_tmpl_stack[-1] += 1
                elif rt == "Token.Punctuation" and f.text == "}":
                    js_tmpl_stack[-1] -= 1

        # 2. Non-interpolated string coalescing (including C/C++/Java char/string & YAML/HTML/Bash strings)
        if rt.startswith("Token.Literal.String") and rt != "Token.Literal.String.Interpol":
            spans = [SourceSpan(f.start, f.end)]
            start_pos, end_pos = f.start, f.end
            pieces = [f.text]
            j = i + 1
            while j < len(eligible):
                nf = eligible[j]
                if nf.start != end_pos or (nf.sub_language or primary_language) != lang or nf.region != f.region:
                    break
                if not nf.raw_type.startswith("Token.Literal.String") or nf.raw_type == "Token.Literal.String.Interpol":
                    break
                spans.append(SourceSpan(nf.start, nf.end))
                pieces.append(nf.text)
                end_pos = nf.end
                j += 1
                if pieces[0] in ('"', "'") and pieces[-1] == pieces[0] and len(pieces) >= 2:
                    break
            full_s = "".join(pieces)
            if full_s in ('"', "'"):
                return ValidationStatus.INVALID_INPUT, tuple(out), [f"Unclosed string literal in {lang} at {start_pos}"]
            out.append(CanonicalToken(CanonicalCategory.STRING_LITERAL, full_s, start_pos, end_pos, tuple(spans), lang, f.region))
            i = j
            continue

        # 3. JSON negative number and JSON key tag rules
        if lang == "json":
            if rt == "Token.Name.Tag":
                out.append(CanonicalToken(CanonicalCategory.STRING_LITERAL, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "json", f.region, subtype="JSON_KEY"))
                i += 1
                continue
            if rt.startswith("Token.Literal.Number"):
                out.append(CanonicalToken(CanonicalCategory.NUMERIC_LITERAL, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "json", f.region))
                i += 1
                continue

        # 4. YAML scalar resolution (YamlLexer emits numbers/bools/null as Token.Name.Variable)
        if lang == "yaml" and rt == "Token.Name.Variable":
            if f.text in _BOOL_NULL_WORDS or f.text == "~":
                cat = CanonicalCategory.BOOLEAN_OR_NULL_LITERAL
            elif f.text.lstrip("-").replace(".", "", 1).isdigit():
                cat = CanonicalCategory.NUMERIC_LITERAL
            else:
                cat = CanonicalCategory.IDENTIFIER
            out.append(CanonicalToken(cat, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), "yaml", f.region))
            i += 1
            continue

        # 5. Maximal-munch operator coalescing across adjacent Operator / operator-like Punctuation tokens
        multi_ops = _LANG_MULTI_OPS.get(lang, frozenset())
        if rt.startswith("Token.Operator") or (rt == "Token.Punctuation" and f.text not in _DELIMITER_CHARS and f.text in {op[0] for op in multi_ops}):
            spans = [SourceSpan(f.start, f.end)]
            cand = f.text
            end_pos = f.end
            j = i + 1
            best_j = i + 1
            best_txt = cand
            best_spans = list(spans)
            while j < len(eligible):
                nf = eligible[j]
                if nf.start != end_pos or (nf.sub_language or primary_language) != lang or nf.region != f.region:
                    break
                if not (nf.raw_type.startswith("Token.Operator") or (nf.raw_type == "Token.Punctuation" and nf.text not in _DELIMITER_CHARS)):
                    break
                nxt_cand = cand + nf.text
                if any(op.startswith(nxt_cand) for op in multi_ops):
                    cand = nxt_cand
                    spans.append(SourceSpan(nf.start, nf.end))
                    end_pos = nf.end
                    j += 1
                    if cand in multi_ops:
                        best_j = j
                        best_txt = cand
                        best_spans = list(spans)
                else:
                    break
            is_delim = (
                best_txt in _DELIMITER_CHARS
                or (lang in ("xml", "html") and best_txt in _XML_TAG_CHARS and best_txt != "=")
                or (lang == "css" and best_txt in (".", ":"))
            )
            cat = CanonicalCategory.DELIMITER if is_delim else CanonicalCategory.OPERATOR
            out.append(CanonicalToken(cat, best_txt, f.start, best_spans[-1].end, tuple(best_spans), lang, f.region))
            i = best_j
            continue

        # 6. Numeric, Keyword, Bool/Null, Delimiter, Identifier, Other
        if lang == "toml" and rt == "Token.Keyword":
            if f.text in _DELIMITER_CHARS:
                out.append(CanonicalToken(CanonicalCategory.DELIMITER, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), lang, f.region))
            else:
                out.append(CanonicalToken(CanonicalCategory.IDENTIFIER, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), lang, f.region))
        elif rt.startswith("Token.Literal.Number"):
            out.append(CanonicalToken(CanonicalCategory.NUMERIC_LITERAL, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), lang, f.region))
        elif rt == "Token.Keyword.Constant" or f.text in _BOOL_NULL_WORDS:
            out.append(CanonicalToken(CanonicalCategory.BOOLEAN_OR_NULL_LITERAL, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), lang, f.region))
        elif rt.startswith("Token.Keyword"):
            out.append(CanonicalToken(CanonicalCategory.KEYWORD, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), lang, f.region))
        elif rt.startswith("Token.Punctuation") or (rt == "Token.Keyword" and f.text in _DELIMITER_CHARS):
            is_delim = (
                f.text in _DELIMITER_CHARS
                or f.text in _XML_TAG_CHARS
                or (lang == "css" and f.text in (".", ":"))
            )
            cat = CanonicalCategory.DELIMITER if is_delim else CanonicalCategory.OPERATOR
            out.append(CanonicalToken(cat, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), lang, f.region))
        elif rt.startswith("Token.Name"):
            out.append(CanonicalToken(CanonicalCategory.IDENTIFIER, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), lang, f.region))
        elif lang in ("bash", "powershell", "batch") and rt == "Token.Text":
            # Non-whitespace Bash/Shell command/arg Text preserved per Section 4.6!
            out.append(CanonicalToken(CanonicalCategory.IDENTIFIER, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), lang, f.region, subtype="SHELL_WORD"))
        elif rt.startswith("Token.Literal"):
            out.append(CanonicalToken(CanonicalCategory.OTHER_LANGUAGE_LITERAL, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), lang, f.region))
        else:
            out.append(CanonicalToken(CanonicalCategory.OTHER_LANGUAGE_LITERAL, f.text, f.start, f.end, (SourceSpan(f.start, f.end),), lang, f.region))
        i += 1

    if js_tmpl_stack:
        return ValidationStatus.INVALID_INPUT, tuple(out), ["Unclosed JavaScript template literal"]
    return ValidationStatus.PASS, tuple(out), []


def normalize_python_stream(
    fragments: tuple[RawFragment, ...], used_fallback: bool
) -> tuple[ValidationStatus, tuple[CanonicalToken, ...], list[str]]:
    """Public entrypoint for unifying stdlib tokenize & Pygments PythonLexer fragments."""
    return _normalize_python(fragments, used_fallback=used_fallback)
