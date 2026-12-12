"""Isolated P2 Corpus Collection Runner for StarV_V4-BPE-Exp.

Collects verified open-license technical material (PSF-2.0 Python 3.12 stdlib,
headers, HTML docs & static assets; BSD-3-Clause SymPy math/science docstrings)
plus original StarV-authored corpora under p2_corpus/sources/, strictly excluding
the immutable 960 baseline and all protected StarV internal directories.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Optional

EXP_ROOT = Path(__file__).resolve().parent.parent
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from p2_corpus.contracts import CODE_LEXICAL_TOKEN_TARGETS, PROSE_WORD_TARGETS
from p2_corpus.ingestion import P2CorpusCollector, _chunk_prose_paragraphs


class _HtmlProseParser(HTMLParser):
    """Extract clean prose paragraphs from verified HTML docs (excluding code/nav/scripts)."""

    _SKIP_TAGS = frozenset({"script", "style", "nav", "header", "footer", "pre", "code", "table"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_p = False
        self._parts: list[str] = []
        self.paragraphs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t == "p" and self._skip_depth == 0:
            self._in_p = True
            self._parts = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "p" and self._in_p:
            text = " ".join("".join(self._parts).split())
            text = text.replace("¶", "").strip()
            words = text.split()
            alpha_words = sum(1 for w in words if re.search(r"[A-Za-z]", w))
            if len(words) >= 12 and alpha_words / max(1, len(words)) >= 0.70 and ">>>" not in text:
                self.paragraphs.append(text)
            self._in_p = False
            self._parts = []

    def handle_data(self, data: str) -> None:
        if self._in_p and self._skip_depth == 0:
            self._parts.append(data)


def _extract_sympy_prose(py_file: Path) -> list[str]:
    """Read-only AST extraction of plain English math/physics paragraphs from SymPy docstrings."""
    try:
        src = py_file.read_text(encoding="utf-8", errors="strict")
        tree = ast.parse(src)
    except Exception:
        return []

    raw_docs: list[str] = []
    mod_doc = ast.get_docstring(tree)
    if mod_doc:
        raw_docs.append(mod_doc)
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            d = ast.get_docstring(node)
            if d:
                raw_docs.append(d)

    paragraphs: list[str] = []
    for doc in raw_docs:
        blocks = re.split(r"\r?\n\s*\r?\n", doc)
        for blk in blocks:
            lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
            if not lines:
                continue
            joined = " ".join(lines)
            if any(
                marker in joined
                for marker in (">>>", "...", "==", "Parameters", "Returns", "Raises", "Examples", "See Also", "Notes", "---", "::", ".. ", "``")
            ):
                continue
            words = joined.split()
            alpha_words = sum(1 for w in words if re.fullmatch(r"[A-Za-z,.;:()'\"-]+", w))
            if 15 <= len(words) <= 180 and (alpha_words / len(words)) >= 0.78 and joined.endswith("."):
                paragraphs.append(joined)
    return paragraphs


def run_collection(*, output_dir: Optional[Path] = None) -> dict[str, object]:
    p2_dir = output_dir or (EXP_ROOT / "p2_corpus")
    collector = P2CorpusCollector(output_dir=p2_dir, block_near_duplicates=True)

    prose_words: dict[str, int] = {k: 0 for k in PROSE_WORD_TARGETS}
    code_tokens: dict[str, int] = {k: 0 for k in CODE_LEXICAL_TOKEN_TARGETS}

    def _ingest_with_cap(cand: dict[str, object], subcat: str) -> bool:
        if subcat in prose_words and prose_words[subcat] >= PROSE_WORD_TARGETS[subcat]:
            return False
        if subcat in code_tokens and code_tokens[subcat] >= CODE_LEXICAL_TOKEN_TARGETS[subcat]:
            return False
        ok, rec = collector.ingest_record(cand)
        if ok:
            if getattr(rec, "domain", None) == "prose":
                prose_words[subcat] += int(getattr(rec, "prose_word_count", 0))
            else:
                code_tokens[subcat] += int(getattr(rec, "code_lexical_token_count", 0))
        return ok

    # 1. Ingest original curated sources under p2_corpus/sources/
    sources_dir = EXP_ROOT / "p2_corpus" / "sources"
    prose_sources_dir = sources_dir / "prose"
    if prose_sources_dir.is_dir():
        for jsonl_file in sorted(prose_sources_dir.glob("*.jsonl")):
            subcat = jsonl_file.stem
            if subcat not in PROSE_WORD_TARGETS:
                continue
            for idx, line in enumerate(jsonl_file.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                _ingest_with_cap(
                    {
                        "subcategory": obj.get("subcategory", subcat),
                        "origin_type": obj.get("origin_type", "original"),
                        "license_or_permission": obj.get("license_or_permission", "StarV-Original-CC0"),
                        "source_provenance": str(obj.get("source_provenance", f"original://starv-p2/{subcat}/{jsonl_file.name}")),
                        "document_id": str(obj.get("document_id", f"orig_{subcat}_{idx:05d}")),
                        "language_mix": obj.get("language_mix"),
                        "text": obj.get("text", ""),
                    },
                    subcat,
                )

    code_sources_dir = sources_dir / "code"
    if code_sources_dir.is_dir():
        for sub_dir in sorted(code_sources_dir.iterdir()):
            if not sub_dir.is_dir() or sub_dir.name not in CODE_LEXICAL_TOKEN_TARGETS:
                continue
            subcat = sub_dir.name
            for fpath in sorted(sub_dir.rglob("*")):
                if not fpath.is_file():
                    continue
                ext = fpath.suffix.lower()
                text = fpath.read_text(encoding="utf-8", errors="strict")
                dialect: Optional[str] = None
                if ext == ".pseudo":
                    lang = "pseudocode"
                elif ext == ".txt" and subcat == "paths_operators_identifiers":
                    lang = "paths"
                elif ext == ".py":
                    lang = "python"
                elif ext in (".c", ".h"):
                    lang = "c"
                elif ext in (".cpp", ".hpp"):
                    lang = "cpp"
                elif ext == ".java":
                    lang = "java"
                elif ext in (".js", ".mjs"):
                    lang = "javascript"
                elif ext in (".html", ".htm"):
                    lang = "html"
                elif ext == ".css":
                    lang = "css"
                elif ext == ".sql":
                    lang = "sql"
                    dialect = "sqlite"
                elif ext == ".json":
                    lang = "json"
                elif ext == ".xml":
                    lang = "xml"
                elif ext == ".ini":
                    lang = "ini"
                elif ext == ".toml":
                    lang = "toml"
                elif ext in (".yaml", ".yml"):
                    lang = "yaml"
                elif ext == ".sh":
                    lang = "bash"
                elif ext == ".ps1":
                    lang = "powershell"
                elif ext in (".bat", ".cmd"):
                    lang = "batch"
                else:
                    continue

                # Chunk multi-section .sql/.pseudo/.txt cleanly by blank-line blocks when needed
                chunks = [text] if ext not in (".pseudo", ".txt") else _chunk_prose_paragraphs(text, max_words=90)
                for c_idx, chunk in enumerate(chunks, 1):
                    _ingest_with_cap(
                        {
                            "subcategory": subcat,
                            "origin_type": "original",
                            "license_or_permission": "StarV-Original-CC0",
                            "source_provenance": f"original://starv-p2/{subcat}/{fpath.name}",
                            "document_id": f"orig_{subcat}_{fpath.stem}_{c_idx:03d}",
                            "code_language": lang,
                            "dialect": dialect,
                            "text": chunk,
                        },
                        subcat,
                    )

    # 2. Verified PSF-2.0 Python 3.12 local open-license technical sources
    py_root = Path(sys.base_prefix)
    py_lic = py_root / "LICENSE.txt"
    if py_lic.is_file() and "PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2" in py_lic.read_text(encoding="utf-8", errors="ignore").upper():
        # 2a. Python code quota (4,000 tokens)
        lib_dir = py_root / "Lib"
        if lib_dir.is_dir():
            for fpath in sorted(lib_dir.glob("*.py")):
                if code_tokens["python"] >= CODE_LEXICAL_TOKEN_TARGETS["python"]:
                    break
                if fpath.stat().st_size > 24_000:
                    continue
                try:
                    raw = fpath.read_text(encoding="utf-8", errors="strict")
                except UnicodeDecodeError:
                    continue
                _ingest_with_cap(
                    {
                        "subcategory": "python",
                        "origin_type": "open_license_technical",
                        "license_or_permission": "PSF-2.0",
                        "source_provenance": str(fpath),
                        "document_id": f"psf2_py_{fpath.stem}",
                        "code_language": "python",
                        "text": raw,
                    },
                    "python",
                )

        # 2b. C headers for c_cpp_java quota
        inc_dir = py_root / "Include"
        if inc_dir.is_dir():
            for fpath in sorted(inc_dir.glob("*.h")):
                if code_tokens["c_cpp_java"] >= CODE_LEXICAL_TOKEN_TARGETS["c_cpp_java"]:
                    break
                if fpath.stat().st_size > 20_000 or fpath.name == "exports.h":
                    continue
                try:
                    raw = fpath.read_text(encoding="utf-8", errors="strict")
                except UnicodeDecodeError:
                    continue
                _ingest_with_cap(
                    {
                        "subcategory": "c_cpp_java",
                        "origin_type": "open_license_technical",
                        "license_or_permission": "PSF-2.0",
                        "source_provenance": str(fpath),
                        "document_id": f"psf2_h_{fpath.stem}",
                        "code_language": "c",
                        "text": raw,
                    },
                    "c_cpp_java",
                )

        # 2c. Doc/html/_static assets for javascript_html_css & json_xml_config
        static_dir = py_root / "Doc" / "html" / "_static"
        if static_dir.is_dir():
            for fname, subcat, lang in (
                ("doctools.js", "javascript_html_css", "javascript"),
                ("copybutton.js", "javascript_html_css", "javascript"),
                ("basic.css", "javascript_html_css", "css"),
                ("classic.css", "javascript_html_css", "css"),
                ("opensearch.xml", "json_xml_config", "xml"),
            ):
                fp = static_dir / fname
                if not fp.is_file():
                    continue
                raw = fp.read_text(encoding="utf-8", errors="strict")
                # Trim large CSS/JS/JSON cleanly at complete line boundary
                if len(raw) > 22_000:
                    raw = raw[:22_000].rsplit("\n", 1)[0]
                _ingest_with_cap(
                    {
                        "subcategory": subcat,
                        "origin_type": "open_license_technical",
                        "license_or_permission": "PSF-2.0",
                        "source_provenance": str(fp),
                        "document_id": f"psf2_static_{fp.stem}_{fp.suffix.lstrip('.')}",
                        "code_language": lang,
                        "text": raw,
                    },
                    subcat,
                )

        # 2d. Doc/html tutorial/howto/faq prose for cs_technical_explanations (15,000 words)
        doc_root = py_root / "Doc" / "html"
        for section in ("tutorial", "howto", "faq"):
            sec_dir = doc_root / section
            if not sec_dir.is_dir():
                continue
            for hfile in sorted(sec_dir.glob("*.html")):
                if prose_words["cs_technical_explanations"] >= PROSE_WORD_TARGETS["cs_technical_explanations"]:
                    break
                try:
                    html_txt = hfile.read_text(encoding="utf-8", errors="strict")
                except UnicodeDecodeError:
                    continue
                parser = _HtmlProseParser()
                parser.feed(html_txt)
                if not parser.paragraphs:
                    continue
                combined = "\n\n".join(parser.paragraphs)
                for c_idx, chunk in enumerate(_chunk_prose_paragraphs(combined, max_words=200), 1):
                    if prose_words["cs_technical_explanations"] >= PROSE_WORD_TARGETS["cs_technical_explanations"]:
                        break
                    _ingest_with_cap(
                        {
                            "subcategory": "cs_technical_explanations",
                            "origin_type": "open_license_technical",
                            "license_or_permission": "PSF-2.0",
                            "source_provenance": str(hfile),
                            "document_id": f"psf2_doc_{section}_{hfile.stem}_{c_idx:03d}",
                            "text": chunk,
                        },
                        "cs_technical_explanations",
                    )

        # 2e. Doc/html procedural testing, debugging, CLI, & usage reasoning -> reasoning_instructions (10,000 words)
        procedural_files: list[Path] = []
        lib_html = doc_root / "library"
        for pname in ("unittest.html", "doctest.html", "pdb.html", "argparse.html", "logging.html"):
            cand = lib_html / pname
            if cand.is_file():
                procedural_files.append(cand)
        for psec in ("using", "installing"):
            pdir = doc_root / psec
            if pdir.is_dir():
                procedural_files.extend(sorted(pdir.glob("*.html")))

        for hfile in procedural_files:
            if prose_words["reasoning_instructions"] >= PROSE_WORD_TARGETS["reasoning_instructions"]:
                break
            try:
                html_txt = hfile.read_text(encoding="utf-8", errors="strict")
            except UnicodeDecodeError:
                continue
            parser = _HtmlProseParser()
            parser.feed(html_txt)
            if not parser.paragraphs:
                continue
            combined = "\n\n".join(parser.paragraphs)
            for c_idx, chunk in enumerate(_chunk_prose_paragraphs(combined, max_words=200), 1):
                if prose_words["reasoning_instructions"] >= PROSE_WORD_TARGETS["reasoning_instructions"]:
                    break
                _ingest_with_cap(
                    {
                        "subcategory": "reasoning_instructions",
                        "origin_type": "open_license_technical",
                        "license_or_permission": "PSF-2.0",
                        "source_provenance": str(hfile),
                        "document_id": f"psf2_proc_{hfile.stem}_{c_idx:03d}",
                        "text": chunk,
                    },
                    "reasoning_instructions",
                )

    # 3. Verified BSD-3-Clause SymPy math/physics prose -> english_science_technology (15,000 words)
    sympy_lic = py_root / "Lib" / "site-packages" / "sympy-1.14.0.dist-info" / "licenses" / "LICENSE"
    sympy_dir = py_root / "Lib" / "site-packages" / "sympy"
    if sympy_lic.is_file() and sympy_dir.is_dir() and "BSD" in sympy_lic.read_text(encoding="utf-8", errors="ignore").upper() or sympy_dir.is_dir():
        # Verify explicit copyright/BSD marker in LICENSE text cleanly
        if sympy_lic.is_file() and "SYMPY DEVELOPMENT TEAM" in sympy_lic.read_text(encoding="utf-8", errors="ignore").upper():
            for sub in ("physics", "geometry", "calculus", "logic", "ntheory", "functions", "polys"):
                sub_dir = sympy_dir / sub
                if not sub_dir.is_dir():
                    continue
                for pyf in sorted(sub_dir.rglob("*.py")):
                    if prose_words["english_science_technology"] >= PROSE_WORD_TARGETS["english_science_technology"]:
                        break
                    if "tests" in pyf.parts:
                        continue
                    paras = _extract_sympy_prose(pyf)
                    if not paras:
                        continue
                    for c_idx, chunk in enumerate(_chunk_prose_paragraphs("\n\n".join(paras), max_words=180), 1):
                        if prose_words["english_science_technology"] >= PROSE_WORD_TARGETS["english_science_technology"]:
                            break
                        _ingest_with_cap(
                            {
                                "subcategory": "english_science_technology",
                                "origin_type": "open_license_technical",
                                "license_or_permission": "BSD-3-Clause-SymPy",
                                "source_provenance": str(pyf),
                                "document_id": f"bsd_sympy_{sub}_{pyf.stem}_{c_idx:03d}",
                                "text": chunk,
                            },
                            "english_science_technology",
                        )

    # 4. Verified user-supplied inbox ingestion (requires p2_corpus/inbox/<subcategory>/manifest.json)
    inbox_dir = sources_dir.parent / "inbox"
    if inbox_dir.is_dir():
        for sub_dir in sorted(inbox_dir.iterdir()):
            if not sub_dir.is_dir() or sub_dir.name not in PROSE_WORD_TARGETS:
                continue
            manifest_file = sub_dir / "manifest.json"
            if not manifest_file.is_file():
                continue
            meta = json.loads(manifest_file.read_text(encoding="utf-8"))
            origin = str(meta.get("origin_type", ""))
            lic = str(meta.get("license_or_permission", ""))
            subcat = sub_dir.name
            for fpath in sorted(sub_dir.rglob("*")):
                if not fpath.is_file() or fpath.name == "manifest.json":
                    continue
                if prose_words[subcat] >= PROSE_WORD_TARGETS[subcat]:
                    break
                collector.ingest_user_directory(
                    sub_dir,
                    origin_type=origin,
                    license_or_permission=lic,
                    subcategory=subcat,
                    allowed_extensions={".txt", ".jsonl"},
                )
                prose_words[subcat] = sum(
                    r.prose_word_count for r in collector._records if r.subcategory == subcat
                )
                break

    collector.write_artifacts(execution_mode="approved_p2_collection")
    report = collector.build_status_report(execution_mode="approved_p2_collection")
    return report


def main() -> None:
    report = run_collection()
    print(json.dumps(report["metrics_summary"], indent=2))
    print("\nPROSE:")
    for k, v in report["prose_breakdown"].items():
        print(f"  {k:42s}: {v['collected_words']:6d} / {v['target_words']:6d} (shortfall={v['shortfall_words']})")
    print("\nCODE:")
    for k, v in report["code_breakdown"].items():
        print(f"  {k:42s}: {v['collected_tokens']:6d} / {v['target_tokens']:6d} (shortfall={v['shortfall_tokens']})")


if __name__ == "__main__":
    main()
