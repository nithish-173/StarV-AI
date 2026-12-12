"""P2 corpus collection, fail-closed validation, directory ingestion, and atomic reporting."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from .contracts import (
    ALLOWED_ORIGIN_TYPES,
    CATEGORY_KIND_BY_SUBCATEGORY,
    CODE_LEXICAL_TOKEN_TARGETS,
    CODE_SUBCATEGORY_BY_LANGUAGE,
    DISALLOWED_LICENSE_MARKERS,
    DISALLOWED_ORIGIN_TYPES,
    P2CorpusRecord,
    P2RejectedRecord,
    P2_PIPELINE_VERSION,
    PROSE_WORD_TARGETS,
    SUPPORTED_FILE_LANGUAGE_BY_EXT,
    TOTAL_CODE_LEXICAL_TOKEN_TARGET,
    TOTAL_NEW_PROSE_WORD_TARGET,
)
from .counters import CorpusCountError, analyze_code_text, analyze_prose_text
from .dedup import DuplicateReviewer
from .isolation import (
    BASELINE_CORPUS_DIR,
    EXP_ROOT,
    ProtectedIsolationError,
    REPO_ROOT,
    assert_source_not_protected,
    load_baseline_snapshot,
    verify_protected_checkpoints,
)

DEFAULT_P2_CORPUS_DIR = EXP_ROOT / "p2_corpus"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".p2_tmp_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _atomic_write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    body = ("\n".join(lines) + "\n") if lines else ""
    _atomic_write_text(path, body)


def validate_source_policy(origin_type: str, license_or_permission: str) -> None:
    """Enforce P1 V1.1 Section 2 Source Policy fail-closed."""
    origin_clean = str(origin_type or "").strip().lower()
    if origin_clean in DISALLOWED_ORIGIN_TYPES:
        raise PermissionError(f"Origin type explicitly prohibited by Source Policy: {origin_type!r}")
    if origin_clean not in ALLOWED_ORIGIN_TYPES:
        raise PermissionError(f"Unrecognized or unapproved origin_type: {origin_type!r}")

    lic_clean = str(license_or_permission or "").strip()
    if lic_clean.lower() in DISALLOWED_LICENSE_MARKERS:
        raise PermissionError(f"License/permission fails Source Policy: {license_or_permission!r}")


def _chunk_prose_paragraphs(text: str, *, max_words: int = 220) -> list[str]:
    """Split prose on paragraph breaks cleanly without altering spellings inside blocks."""
    raw_blocks = re.split(r"\r?\n\s*\r?\n", text)
    chunks: list[str] = []
    current_parts: list[str] = []
    current_words = 0

    for block in raw_blocks:
        stripped = block.strip()
        if not stripped:
            continue
        words_in_block = len(stripped.split())
        if current_parts and (current_words + words_in_block > max_words):
            chunks.append("\n\n".join(current_parts))
            current_parts = [stripped]
            current_words = words_in_block
        else:
            current_parts.append(stripped)
            current_words += words_in_block

    if current_parts:
        chunks.append("\n\n".join(current_parts))
    return chunks


def discover_approved_local_open_sources() -> list[dict[str, object]]:
    """Read-only verification of local PSF-2.0 Python 3.12 sources outside StarV protected paths."""
    py_root = Path(sys.base_prefix)
    license_file = py_root / "LICENSE.txt"
    sources: list[dict[str, object]] = []
    if not license_file.is_file():
        return sources

    try:
        license_text = license_file.read_text(encoding="utf-8", errors="strict")
    except OSError:
        return sources

    if "PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2" not in license_text.upper():
        return sources

    license_sha = hashlib.sha256(license_file.read_bytes()).hexdigest()
    for name, rel_dir, default_subcat, default_lang, ext in (
        ("python312_stdlib", "Lib", "python", "python", ".py"),
        ("python312_c_headers", "Include", "c_cpp_java", "c", ".h"),
        ("python312_docs_html", "Doc/html", "cs_technical_explanations", None, ".html"),
    ):
        target = py_root / rel_dir
        if target.is_dir():
            sources.append(
                {
                    "source_name": name,
                    "path": str(target),
                    "license": "PSF-2.0",
                    "origin_type": "open_license_technical",
                    "license_evidence": str(license_file),
                    "license_sha256": license_sha,
                    "default_subcategory": default_subcat,
                    "code_language": default_lang,
                    "extension_hint": ext,
                }
            )
    return sources


class P2CorpusCollector:
    """Isolated StarV V4-BPE-Exp P2 corpus ingestion, counting, dedup, and reporting manager."""

    def __init__(
        self,
        *,
        output_dir: Path = DEFAULT_P2_CORPUS_DIR,
        baseline_dir: Path = BASELINE_CORPUS_DIR,
        repo_root: Path = REPO_ROOT,
        near_duplicate_threshold: float = 0.85,
        block_near_duplicates: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.baseline_dir = Path(baseline_dir)
        self.repo_root = Path(repo_root)
        self.block_near_duplicates = bool(block_near_duplicates)

        self.baseline = load_baseline_snapshot(self.baseline_dir)
        self.dedup = DuplicateReviewer(
            baseline_hashes=self.baseline.sha256_set,
            near_duplicate_threshold=near_duplicate_threshold,
        )
        self._records: list[P2CorpusRecord] = []
        self._rejected: list[P2RejectedRecord] = []
        self._seq_by_subcategory: dict[str, int] = defaultdict(int)
        self._seen_record_ids: set[str] = set()

    def _next_record_id(self, domain: str, subcategory: str) -> str:
        self._seq_by_subcategory[subcategory] += 1
        idx = self._seq_by_subcategory[subcategory]
        candidate = f"v4bpe_p2_{domain}_{subcategory}_{idx:05d}"
        while candidate in self._seen_record_ids or candidate in self.baseline.record_id_set:
            self._seq_by_subcategory[subcategory] += 1
            idx = self._seq_by_subcategory[subcategory]
            candidate = f"v4bpe_p2_{domain}_{subcategory}_{idx:05d}"
        return candidate

    def _reject(
        self,
        *,
        candidate_ref: str,
        reason: str,
        category_or_subcategory: str,
        source_provenance: str,
        sha256_raw: Optional[str] = None,
    ) -> P2RejectedRecord:
        entry = P2RejectedRecord(
            candidate_ref=candidate_ref,
            reason=reason,
            category_or_subcategory=category_or_subcategory,
            source_provenance=source_provenance,
            sha256_raw=sha256_raw,
            timestamp=_now_iso(),
        )
        self._rejected.append(entry)
        return entry

    def ingest_record(self, candidate: dict[str, object]) -> tuple[bool, P2CorpusRecord | P2RejectedRecord]:
        """Validate, count, deduplicate, and accept/reject a single P2 corpus record."""
        subcategory = str(candidate.get("subcategory", "")).strip()
        origin_type = str(candidate.get("origin_type", "")).strip()
        license_perm = str(candidate.get("license_or_permission", "")).strip()
        source_prov = str(candidate.get("source_provenance", "")).strip()
        document_id = str(candidate.get("document_id", "")).strip()
        raw_text = candidate.get("text")
        supplied_id = str(candidate.get("record_id", "")).strip()
        candidate_ref = supplied_id or document_id or source_prov or "<unnamed>"

        domain = CATEGORY_KIND_BY_SUBCATEGORY.get(subcategory)
        if domain is None:
            return False, self._reject(
                candidate_ref=candidate_ref,
                reason=f"Unsupported P2 subcategory: {subcategory!r}",
                category_or_subcategory=subcategory or "unknown",
                source_provenance=source_prov,
            )

        try:
            assert_source_not_protected(source_prov, repo_root=self.repo_root)
            validate_source_policy(origin_type, license_perm)
        except (ProtectedIsolationError, PermissionError) as exc:
            return False, self._reject(
                candidate_ref=candidate_ref,
                reason=str(exc),
                category_or_subcategory=subcategory,
                source_provenance=source_prov,
            )

        if not document_id:
            return False, self._reject(
                candidate_ref=candidate_ref,
                reason="Missing required document_id for document-level split isolation.",
                category_or_subcategory=subcategory,
                source_provenance=source_prov,
            )

        if not isinstance(raw_text, str):
            return False, self._reject(
                candidate_ref=candidate_ref,
                reason="Candidate text must be a UTF-8 string.",
                category_or_subcategory=subcategory,
                source_provenance=source_prov,
            )

        if domain == "prose":
            try:
                metrics = analyze_prose_text(raw_text)
            except CorpusCountError as exc:
                return False, self._reject(
                    candidate_ref=candidate_ref,
                    reason=str(exc),
                    category_or_subcategory=subcategory,
                    source_provenance=source_prov,
                )

            if subcategory == "tamil" and not metrics.has_tamil_script:
                return False, self._reject(
                    candidate_ref=candidate_ref,
                    reason="Tamil category record must contain Tamil Unicode script (U+0B80..U+0BFF).",
                    category_or_subcategory=subcategory,
                    source_provenance=source_prov,
                    sha256_raw=metrics.sha256_raw,
                )

            if subcategory == "tanglish" and metrics.script_mix not in {"Latin", "Mixed_Tamil_Latin"}:
                return False, self._reject(
                    candidate_ref=candidate_ref,
                    reason=f"Tanglish category must be Latin or Mixed_Tamil_Latin script, got {metrics.script_mix}.",
                    category_or_subcategory=subcategory,
                    source_provenance=source_prov,
                    sha256_raw=metrics.sha256_raw,
                )

            record_id = supplied_id or self._next_record_id("prose", subcategory)
            dup = self.dedup.check_and_register(
                record_id,
                metrics.sha256_raw,
                raw_text,
                register_on_accept=False,
            )
            if dup.is_exact_duplicate:
                return False, self._reject(
                    candidate_ref=record_id,
                    reason=f"Exact duplicate ({dup.duplicate_scope})",
                    category_or_subcategory=subcategory,
                    source_provenance=source_prov,
                    sha256_raw=metrics.sha256_raw,
                )
            if self.block_near_duplicates and dup.is_near_duplicate_warning:
                return False, self._reject(
                    candidate_ref=record_id,
                    reason=f"Near duplicate above threshold ({dup.near_duplicate_score} vs {dup.nearest_record_id})",
                    category_or_subcategory=subcategory,
                    source_provenance=source_prov,
                    sha256_raw=metrics.sha256_raw,
                )

            self.dedup.check_and_register(record_id, metrics.sha256_raw, raw_text, register_on_accept=True)
            self._seen_record_ids.add(record_id)
            near_warn = (
                {"score": dup.near_duplicate_score, "nearest_record_id": dup.nearest_record_id}
                if dup.is_near_duplicate_warning
                else None
            )
            lang_mix = str(
                candidate.get("language_mix")
                or ("ta" if subcategory == "tamil" else "ta-Latn" if subcategory == "tanglish" else "en")
            )
            accepted = P2CorpusRecord(
                record_id=record_id,
                domain="prose",
                subcategory=subcategory,
                language_mix=lang_mix,
                script_mix=metrics.script_mix,
                source_provenance=source_prov,
                origin_type=origin_type,
                license_or_permission=license_perm,
                document_id=document_id,
                sha256_raw=metrics.sha256_raw,
                utf8_byte_count=metrics.utf8_byte_count,
                prose_word_count=metrics.prose_word_count,
                code_lexical_token_count=0,
                bpe_token_count=None,
                nfc_status=metrics.nfc_status,
                nfkc_status=metrics.nfkc_status,
                code_language=None,
                dialect=None,
                timestamp=_now_iso(),
                text=raw_text,
                near_duplicate_warning=near_warn,
                metadata={
                    "tamil_char_count": metrics.tamil_char_count,
                    "tamil_combining_mark_count": metrics.tamil_combining_mark_count,
                },
            )
            self._records.append(accepted)
            return True, accepted

        # Code domain: strictly analyzed via P1 V1.3 lexer and NEVER counted as prose words.
        code_lang = str(candidate.get("code_language") or "").strip().lower()
        dialect = str(candidate.get("dialect")).strip().lower() if candidate.get("dialect") else None
        transcript_mode = bool(candidate.get("transcript_mode", False))

        expected_subcat = CODE_SUBCATEGORY_BY_LANGUAGE.get(code_lang)
        if expected_subcat is None:
            return False, self._reject(
                candidate_ref=candidate_ref,
                reason=f"Unsupported or missing code_language {code_lang!r} for code subcategory {subcategory}.",
                category_or_subcategory=subcategory,
                source_provenance=source_prov,
            )
        if expected_subcat != subcategory:
            return False, self._reject(
                candidate_ref=candidate_ref,
                reason=f"code_language {code_lang!r} belongs to {expected_subcat!r}, not {subcategory!r}.",
                category_or_subcategory=subcategory,
                source_provenance=source_prov,
            )

        try:
            code_metrics = analyze_code_text(
                raw_text,
                code_lang,
                dialect=dialect,
                transcript_mode=transcript_mode,
            )
        except CorpusCountError as exc:
            return False, self._reject(
                candidate_ref=candidate_ref,
                reason=str(exc),
                category_or_subcategory=subcategory,
                source_provenance=source_prov,
            )

        record_id = supplied_id or self._next_record_id("code", subcategory)
        dup = self.dedup.check_and_register(
            record_id,
            code_metrics.sha256_raw,
            raw_text,
            register_on_accept=False,
        )
        if dup.is_exact_duplicate:
            return False, self._reject(
                candidate_ref=record_id,
                reason=f"Exact duplicate ({dup.duplicate_scope})",
                category_or_subcategory=subcategory,
                source_provenance=source_prov,
                sha256_raw=code_metrics.sha256_raw,
            )
        if self.block_near_duplicates and dup.is_near_duplicate_warning:
            return False, self._reject(
                candidate_ref=record_id,
                reason=f"Near duplicate above threshold ({dup.near_duplicate_score} vs {dup.nearest_record_id})",
                category_or_subcategory=subcategory,
                source_provenance=source_prov,
                sha256_raw=code_metrics.sha256_raw,
            )

        self.dedup.check_and_register(record_id, code_metrics.sha256_raw, raw_text, register_on_accept=True)
        self._seen_record_ids.add(record_id)
        near_warn = (
            {"score": dup.near_duplicate_score, "nearest_record_id": dup.nearest_record_id}
            if dup.is_near_duplicate_warning
            else None
        )
        accepted = P2CorpusRecord(
            record_id=record_id,
            domain="code",
            subcategory=subcategory,
            language_mix="code",
            script_mix="Latin",
            source_provenance=source_prov,
            origin_type=origin_type,
            license_or_permission=license_perm,
            document_id=document_id,
            sha256_raw=code_metrics.sha256_raw,
            utf8_byte_count=code_metrics.utf8_byte_count,
            prose_word_count=0,
            code_lexical_token_count=code_metrics.code_lexical_token_count,
            bpe_token_count=None,
            nfc_status=True,
            nfkc_status=True,
            code_language=code_metrics.language,
            dialect=code_metrics.dialect,
            timestamp=_now_iso(),
            text=raw_text,
            near_duplicate_warning=near_warn,
            metadata={
                "lexer_name": code_metrics.lexer_name,
                "lexer_version": code_metrics.lexer_version,
                "normalization_version": code_metrics.normalization_version,
                "grammar_version": code_metrics.grammar_version,
                "separated_prose_words": code_metrics.separated_prose_word_count,
                "separated_comment_words": code_metrics.separated_comment_word_count,
            },
        )
        self._records.append(accepted)
        return True, accepted

    def ingest_user_directory(
        self,
        directory: Path | str,
        *,
        origin_type: str,
        license_or_permission: str,
        subcategory: str,
        code_language: Optional[str] = None,
        dialect: Optional[str] = None,
        recursive: bool = True,
        allowed_extensions: Optional[set[str] | frozenset[str]] = None,
        max_files: Optional[int] = None,
        chunk_max_words: int = 220,
    ) -> dict[str, int]:
        """Fail-closed ingestion from a verified user-supplied local corpus directory."""
        root_dir = Path(directory).resolve()
        if not root_dir.is_dir():
            raise FileNotFoundError(f"User-supplied directory does not exist: {root_dir}")

        assert_source_not_protected(str(root_dir), repo_root=self.repo_root)
        validate_source_policy(origin_type, license_or_permission)

        domain = CATEGORY_KIND_BY_SUBCATEGORY.get(subcategory)
        if domain is None:
            raise ValueError(f"Unsupported P2 subcategory: {subcategory!r}")

        files_iter = sorted(root_dir.rglob("*") if recursive else root_dir.glob("*"))
        files = [p for p in files_iter if p.is_file()]
        if max_files is not None:
            files = files[:max_files]

        stats = {"files_scanned": 0, "accepted_records": 0, "rejected_records": 0}
        for file_path in files:
            ext = file_path.suffix.lower()
            if allowed_extensions is not None and ext not in allowed_extensions:
                continue

            stats["files_scanned"] += 1
            rel_doc = f"{root_dir.name}/{file_path.relative_to(root_dir).as_posix()}"
            try:
                text = file_path.read_bytes().decode("utf-8", errors="strict")
            except (UnicodeDecodeError, OSError) as exc:
                self._reject(
                    candidate_ref=rel_doc,
                    reason=f"Strict UTF-8/read error: {exc}",
                    category_or_subcategory=subcategory,
                    source_provenance=str(file_path),
                )
                stats["rejected_records"] += 1
                continue

            if domain == "prose":
                if ext == ".jsonl":
                    for line_idx, raw_line in enumerate(text.splitlines(), 1):
                        if not raw_line.strip():
                            continue
                        try:
                            obj = json.loads(raw_line)
                        except json.JSONDecodeError as exc:
                            self._reject(
                                candidate_ref=f"{rel_doc}#L{line_idx}",
                                reason=f"Invalid JSONL: {exc}",
                                category_or_subcategory=subcategory,
                                source_provenance=str(file_path),
                            )
                            stats["rejected_records"] += 1
                            continue
                        ok, _ = self.ingest_record(
                            {
                                "subcategory": obj.get("subcategory", subcategory),
                                "origin_type": origin_type,
                                "license_or_permission": license_or_permission,
                                "source_provenance": str(file_path),
                                "document_id": str(obj.get("document_id") or f"{rel_doc}#L{line_idx}"),
                                "language_mix": obj.get("language_mix"),
                                "text": obj.get("text", ""),
                            }
                        )
                        stats["accepted_records" if ok else "rejected_records"] += 1
                else:
                    for chunk_idx, chunk in enumerate(_chunk_prose_paragraphs(text, max_words=chunk_max_words), 1):
                        ok, _ = self.ingest_record(
                            {
                                "subcategory": subcategory,
                                "origin_type": origin_type,
                                "license_or_permission": license_or_permission,
                                "source_provenance": str(file_path),
                                "document_id": f"{rel_doc}#chunk_{chunk_idx}",
                                "text": chunk,
                            }
                        )
                        stats["accepted_records" if ok else "rejected_records"] += 1
            else:
                resolved_lang = code_language
                resolved_dialect = dialect
                if not resolved_lang and ext in SUPPORTED_FILE_LANGUAGE_BY_EXT:
                    resolved_lang, auto_dialect = SUPPORTED_FILE_LANGUAGE_BY_EXT[ext]
                    resolved_dialect = resolved_dialect or auto_dialect
                ok, _ = self.ingest_record(
                    {
                        "subcategory": subcategory,
                        "origin_type": origin_type,
                        "license_or_permission": license_or_permission,
                        "source_provenance": str(file_path),
                        "document_id": rel_doc,
                        "code_language": resolved_lang,
                        "dialect": resolved_dialect,
                        "text": text,
                    }
                )
                stats["accepted_records" if ok else "rejected_records"] += 1

        return stats

    def build_status_report(self, *, execution_mode: str = "pipeline_and_staged_collection") -> dict[str, object]:
        """Compute full P2 quota, shortfall, reporting metrics, and integrity report."""
        prose_words_by_cat = {cat: 0 for cat in PROSE_WORD_TARGETS}
        code_tokens_by_cat = {cat: 0 for cat in CODE_LEXICAL_TOKEN_TARGETS}
        records_by_cat: dict[str, int] = defaultdict(int)
        bytes_by_cat: dict[str, int] = defaultdict(int)
        near_duplicate_warnings = 0

        for rec in self._records:
            records_by_cat[rec.subcategory] += 1
            bytes_by_cat[rec.subcategory] += rec.utf8_byte_count
            if rec.near_duplicate_warning is not None:
                near_duplicate_warnings += 1
            if rec.domain == "prose":
                prose_words_by_cat[rec.subcategory] += rec.prose_word_count
            else:
                code_tokens_by_cat[rec.subcategory] += rec.code_lexical_token_count

        total_prose_words = sum(prose_words_by_cat.values())
        total_code_tokens = sum(code_tokens_by_cat.values())
        total_bytes = sum(r.utf8_byte_count for r in self._records)

        prose_shortfalls = {
            cat: {
                "target_words": target,
                "collected_words": prose_words_by_cat[cat],
                "shortfall_words": max(0, target - prose_words_by_cat[cat]),
            }
            for cat, target in PROSE_WORD_TARGETS.items()
        }
        code_shortfalls = {
            cat: {
                "target_tokens": target,
                "collected_tokens": code_tokens_by_cat[cat],
                "shortfall_tokens": max(0, target - code_tokens_by_cat[cat]),
            }
            for cat, target in CODE_LEXICAL_TOKEN_TARGETS.items()
        }

        checkpoint_digests = verify_protected_checkpoints(repo_root=self.repo_root)
        baseline_after = load_baseline_snapshot(self.baseline_dir)
        baseline_unchanged = baseline_after.artifact_sha256_map == self.baseline.artifact_sha256_map

        return {
            "experiment": "StarV_V4-BPE-Exp",
            "phase": "P2_Corpus_Collection",
            "pipeline_version": P2_PIPELINE_VERSION,
            "generated_at": _now_iso(),
            "execution_mode": execution_mode,
            "metrics_summary": {
                "prose_word_count": total_prose_words,
                "code_lexical_token_count": total_code_tokens,
                "bpe_token_count": None,
                "record_count": len(self._records),
                "utf8_byte_count": total_bytes,
                "rejected_count": len(self._rejected),
                "near_duplicate_warnings": near_duplicate_warnings,
            },
            "targets": {
                "new_prose_word_target": TOTAL_NEW_PROSE_WORD_TARGET,
                "new_code_lexical_token_target": TOTAL_CODE_LEXICAL_TOKEN_TARGET,
            },
            "prose_breakdown": prose_shortfalls,
            "code_breakdown": code_shortfalls,
            "baseline_segregation": {
                "baseline_records_count": self.baseline.record_count,
                "baseline_artifacts_count": self.baseline.artifact_count,
                "baseline_excluded_from_p2_quotas": True,
                "baseline_immutable_verified": baseline_unchanged,
            },
            "protected_integrity": {
                **checkpoint_digests,
                "training_executed": False,
                "production_changes": False,
            },
            "local_open_sources_discovered": discover_approved_local_open_sources(),
        }

    def write_artifacts(self, *, execution_mode: str = "pipeline_and_staged_collection") -> dict[str, Path]:
        """Atomically persist staged P2 raw/validated/rejected JSONL, manifest, and status report."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}

        by_subcat: dict[str, list[P2CorpusRecord]] = defaultdict(list)
        for rec in self._records:
            by_subcat[rec.subcategory].append(rec)

        for subcat in sorted(CATEGORY_KIND_BY_SUBCATEGORY):
            domain = CATEGORY_KIND_BY_SUBCATEGORY[subcat]
            out_path = self.output_dir / "raw" / domain / f"{subcat}.jsonl"
            _atomic_write_jsonl(out_path, [r.to_dict() for r in by_subcat.get(subcat, [])])
            paths[f"raw:{subcat}"] = out_path

        validated_path = self.output_dir / "validated" / "p2_validated_records.jsonl"
        _atomic_write_jsonl(validated_path, [r.to_dict() for r in self._records])
        paths["validated"] = validated_path

        rejected_path = self.output_dir / "rejected" / "excluded_candidates.jsonl"
        _atomic_write_jsonl(rejected_path, [r.to_dict() for r in self._rejected])
        paths["rejected"] = rejected_path

        report = self.build_status_report(execution_mode=execution_mode)
        report_path = self.output_dir / "reports" / "p2_collection_status_report.json"
        _atomic_write_json(report_path, report)
        paths["report"] = report_path

        manifest = {
            "manifest_version": "2.0",
            "experiment": "StarV_V4-BPE-Exp",
            "phase": "P2_Corpus_Collection",
            "generated_at": _now_iso(),
            "metrics_summary": report["metrics_summary"],
            "baseline_segregation": report["baseline_segregation"],
            "file_sha256": {
                "validated/p2_validated_records.jsonl": hashlib.sha256(validated_path.read_bytes()).hexdigest(),
                "rejected/excluded_candidates.jsonl": hashlib.sha256(rejected_path.read_bytes()).hexdigest(),
            },
            "record_hashes": [
                {
                    "record_id": rec.record_id,
                    "domain": rec.domain,
                    "subcategory": rec.subcategory,
                    "sha256_raw": rec.sha256_raw,
                    "document_id": rec.document_id,
                }
                for rec in self._records
            ],
        }
        manifest_path = self.output_dir / "manifests" / "p2_corpus_manifest.json"
        _atomic_write_json(manifest_path, manifest)
        paths["manifest"] = manifest_path
        return paths
