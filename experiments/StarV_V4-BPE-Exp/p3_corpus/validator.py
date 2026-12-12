"""P3 Corpus Validation, Document-Level Split Separation, Cross-Split Leakage Audit & Freeze Gate."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from p2_corpus.contracts import (
    ALLOWED_ORIGIN_TYPES,
    CATEGORY_KIND_BY_SUBCATEGORY,
    CODE_LEXICAL_TOKEN_TARGETS,
    DISALLOWED_LICENSE_MARKERS,
    PROSE_WORD_TARGETS,
    TOTAL_CODE_LEXICAL_TOKEN_TARGET,
    TOTAL_NEW_PROSE_WORD_TARGET,
)
from p2_corpus.isolation import (
    BASELINE_CORPUS_DIR,
    EXP_ROOT,
    REPO_ROOT,
    load_baseline_snapshot,
    verify_protected_checkpoints,
)

DEFAULT_P2_VALIDATED = EXP_ROOT / "p2_corpus" / "validated" / "p2_validated_records.jsonl"
DEFAULT_P3_DIR = EXP_ROOT / "p3_corpus"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".p3_tmp_", suffix=".tmp", dir=str(path.parent))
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


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    body = ("\n".join(lines) + "\n") if lines else ""
    _atomic_write_text(path, body)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key detected: {k!r}")
        out[k] = v
    return out


def _diagnostic_norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).strip().lower())


def _canonical_doc_hash(document_id: str) -> int:
    return int(hashlib.sha256(document_id.encode("utf-8")).hexdigest()[:16], 16)


@dataclass(frozen=True, slots=True)
class P3ValidationResult:
    """Summary returned after P3 structural, isolation, split, and quota checks."""

    freeze_status: str
    structural_status: str
    isolation_status: str
    cross_split_leakage_status: str
    quota_status: str
    record_count: int
    split_counts: dict[str, int]
    prose_word_count: int
    code_lexical_token_count: int
    report_path: Path
    manifest_path: Path


class P3Validator:
    """Fail-closed P3 validator, deterministic document-level splitter, and freeze auditor."""

    REQUIRED_FIELDS = frozenset(
        {
            "record_id",
            "domain",
            "subcategory",
            "source_provenance",
            "origin_type",
            "license_or_permission",
            "document_id",
            "sha256_raw",
            "utf8_byte_count",
            "prose_word_count",
            "code_lexical_token_count",
            "text",
        }
    )

    def __init__(
        self,
        *,
        p2_validated_path: Path = DEFAULT_P2_VALIDATED,
        output_dir: Path = DEFAULT_P3_DIR,
        baseline_dir: Path = BASELINE_CORPUS_DIR,
        repo_root: Path = REPO_ROOT,
    ) -> None:
        self.p2_validated_path = Path(p2_validated_path)
        self.output_dir = Path(output_dir)
        self.baseline_dir = Path(baseline_dir)
        self.repo_root = Path(repo_root)

    def _load_and_validate_records(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        errors: list[dict[str, Any]] = []
        records: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()

        if not self.p2_validated_path.is_file():
            errors.append({"line": 0, "reason": f"Missing P2 validated file: {self.p2_validated_path}"})
            return records, errors

        baseline = load_baseline_snapshot(self.baseline_dir)
        baseline_norm_texts: set[str] = set()
        baseline_file = self.baseline_dir / "validated" / "validated_records.jsonl"
        if baseline_file.is_file():
            for raw_line in baseline_file.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                bobj = json.loads(raw_line)
                btxt = bobj.get("text")
                if isinstance(btxt, str):
                    baseline_norm_texts.add(_diagnostic_norm(btxt))

        raw_lines = self.p2_validated_path.read_bytes().decode("utf-8", errors="strict").splitlines()
        for line_no, raw in enumerate(raw_lines, 1):
            if not raw.strip():
                errors.append({"line": line_no, "reason": "Blank JSONL line not permitted in P3 input."})
                continue
            try:
                rec = json.loads(raw, object_pairs_hook=_reject_duplicate_json_keys)
            except (json.JSONDecodeError, ValueError) as exc:
                errors.append({"line": line_no, "reason": f"Malformed JSON / duplicate keys: {exc}"})
                continue

            missing = self.REQUIRED_FIELDS - set(rec.keys())
            if missing:
                errors.append({"line": line_no, "reason": f"Missing required schema fields: {sorted(missing)}"})
                continue

            text = rec["text"]
            if not isinstance(text, str) or not text.strip():
                errors.append({"line": line_no, "reason": "Record text must be a non-empty UTF-8 string."})
                continue

            try:
                raw_bytes = text.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                errors.append({"line": line_no, "reason": f"Strict UTF-8 check failed: {exc}"})
                continue

            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha != rec["sha256_raw"] or len(raw_bytes) != rec["utf8_byte_count"]:
                errors.append({"line": line_no, "reason": f"SHA256/byte mismatch for {rec['record_id']}"})
                continue

            # Control char guard (allow \n, \r, \t only)
            bad_ctrl = [ch for ch in text if unicodedata.category(ch) == "Cc" and ch not in "\n\r\t"]
            if bad_ctrl:
                errors.append({"line": line_no, "reason": f"Disallowed control character(s) in {rec['record_id']}"})
                continue

            origin = str(rec["origin_type"]).strip().lower()
            lic = str(rec["license_or_permission"]).strip().lower()
            if origin not in ALLOWED_ORIGIN_TYPES or lic in DISALLOWED_LICENSE_MARKERS:
                errors.append({"line": line_no, "reason": f"Provenance/license policy violation in {rec['record_id']}"})
                continue

            subcat = str(rec["subcategory"])
            expected_domain = CATEGORY_KIND_BY_SUBCATEGORY.get(subcat)
            if expected_domain != rec["domain"]:
                errors.append({"line": line_no, "reason": f"Domain/subcategory mismatch in {rec['record_id']}"})
                continue

            rid = str(rec["record_id"])
            if rid in seen_ids or rid in baseline.record_id_set:
                errors.append({"line": line_no, "reason": f"Duplicate/baseline colliding record_id: {rid}"})
                continue
            if actual_sha in seen_hashes or actual_sha in baseline.sha256_set:
                errors.append({"line": line_no, "reason": f"Duplicate/baseline colliding sha256_raw: {actual_sha}"})
                continue
            if _diagnostic_norm(text) in baseline_norm_texts:
                errors.append({"line": line_no, "reason": f"Normalized text overlap with 960 baseline in {rid}"})
                continue

            seen_ids.add(rid)
            seen_hashes.add(actual_sha)
            records.append(rec)

        return records, errors

    @staticmethod
    def assign_document_splits(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        """Deterministic stratified document-level split (approx 80% train, 10% val, 10% test)."""
        # Group globally by document_id first so identical document_ids never split across buckets
        doc_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
        doc_primary_subcat: dict[str, str] = {}
        for rec in records:
            doc_id = str(rec["document_id"])
            doc_records[doc_id].append(rec)
            doc_primary_subcat.setdefault(doc_id, str(rec["subcategory"]))

        docs_by_subcat: dict[str, list[str]] = defaultdict(list)
        for doc_id, subcat in doc_primary_subcat.items():
            docs_by_subcat[subcat].append(doc_id)

        doc_to_split: dict[str, str] = {}
        for subcat in sorted(docs_by_subcat):
            ranked = sorted(docs_by_subcat[subcat], key=lambda d: (_canonical_doc_hash(d), d))
            n = len(ranked)
            if n >= 3:
                n_val = max(1, round(n * 0.10))
                n_test = max(1, round(n * 0.10))
                if n_val + n_test >= n:
                    n_val = 1
                    n_test = 1
                test_docs = ranked[:n_test]
                val_docs = ranked[n_test : n_test + n_val]
                train_docs = ranked[n_test + n_val :]
            elif n == 2:
                test_docs = []
                val_docs = [ranked[0]]
                train_docs = [ranked[1]]
            else:
                test_docs = []
                val_docs = []
                train_docs = ranked

            for d in train_docs:
                doc_to_split[d] = "train"
            for d in val_docs:
                doc_to_split[d] = "validation"
            for d in test_docs:
                doc_to_split[d] = "test"

        splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
        for rec in records:
            split_name = doc_to_split[str(rec["document_id"])]
            rec_copy = dict(rec)
            rec_copy["split"] = split_name
            splits[split_name].append(rec_copy)
        return splits

    @staticmethod
    def audit_cross_split_leakage(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        """Verify zero document_id, record_id, sha256_raw, and normalized text leakage across splits."""
        names = ("train", "validation", "test")
        by_split_docs = {s: {str(r["document_id"]) for r in splits[s]} for s in names}
        by_split_ids = {s: {str(r["record_id"]) for r in splits[s]} for s in names}
        by_split_sha = {s: {str(r["sha256_raw"]) for r in splits[s]} for s in names}
        by_split_norm = {s: {_diagnostic_norm(str(r["text"])) for r in splits[s]} for s in names}

        doc_overlaps: dict[str, list[str]] = {}
        id_overlaps: dict[str, list[str]] = {}
        sha_overlaps: dict[str, list[str]] = {}
        norm_overlaps: dict[str, int] = {}

        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                key = f"{a}_vs_{b}"
                doc_overlaps[key] = sorted(by_split_docs[a] & by_split_docs[b])
                id_overlaps[key] = sorted(by_split_ids[a] & by_split_ids[b])
                sha_overlaps[key] = sorted(by_split_sha[a] & by_split_sha[b])
                norm_overlaps[key] = len(by_split_norm[a] & by_split_norm[b])

        leak_found = (
            any(doc_overlaps.values())
            or any(id_overlaps.values())
            or any(sha_overlaps.values())
            or any(v > 0 for v in norm_overlaps.values())
        )
        return {
            "status": "FAIL" if leak_found else "PASS",
            "document_id_overlaps": doc_overlaps,
            "record_id_overlaps": id_overlaps,
            "sha256_overlaps": sha_overlaps,
            "normalized_text_overlap_counts": norm_overlaps,
        }

    @staticmethod
    def audit_unicode_and_tamil(records: list[dict[str, Any]]) -> dict[str, Any]:
        """Audit NFC/NFKC distribution and Tamil canonical decomposition coverage without altering text."""
        nfc_true = 0
        nfkc_true = 0
        tamil_records = 0
        tamil_nfc_true = 0
        tamil_combining_total = 0
        tamil_nfd_diff_count = 0

        for rec in records:
            txt = str(rec["text"])
            is_nfc = unicodedata.is_normalized("NFC", txt)
            is_nfkc = unicodedata.is_normalized("NFKC", txt)
            if is_nfc:
                nfc_true += 1
            if is_nfkc:
                nfkc_true += 1
            if any(0x0B80 <= ord(ch) <= 0x0BFF for ch in txt):
                tamil_records += 1
                if is_nfc:
                    tamil_nfc_true += 1
                tamil_combining_total += sum(
                    1 for ch in txt if 0x0B80 <= ord(ch) <= 0x0BFF and unicodedata.category(ch).startswith("M")
                )
                if unicodedata.normalize("NFD", txt) != txt:
                    tamil_nfd_diff_count += 1

        return {
            "total_records": len(records),
            "nfc_compliant_records": nfc_true,
            "nfkc_compliant_records": nfkc_true,
            "tamil_script_records": tamil_records,
            "tamil_nfc_compliant_records": tamil_nfc_true,
            "tamil_combining_mark_count": tamil_combining_total,
            "tamil_records_with_decomposable_forms": tamil_nfd_diff_count,
            "status": "PASS" if len(records) > 0 and tamil_records > 0 else "INCOMPLETE",
        }

    def run(self) -> P3ValidationResult:
        records, errors = self._load_and_validate_records()
        checkpoint_digests = verify_protected_checkpoints(repo_root=self.repo_root)
        baseline = load_baseline_snapshot(self.baseline_dir)

        structural_status = "PASS" if not errors and len(records) > 0 else "FAIL"
        isolation_status = "PASS" if not errors else "FAIL"

        splits = self.assign_document_splits(records)
        leakage = self.audit_cross_split_leakage(splits)
        unicode_audit = self.audit_unicode_and_tamil(records)

        prose_words_by_cat: dict[str, int] = {k: 0 for k in PROSE_WORD_TARGETS}
        code_tokens_by_cat: dict[str, int] = {k: 0 for k in CODE_LEXICAL_TOKEN_TARGETS}
        for rec in records:
            subcat = str(rec["subcategory"])
            if rec["domain"] == "prose":
                prose_words_by_cat[subcat] += int(rec["prose_word_count"])
            else:
                code_tokens_by_cat[subcat] += int(rec["code_lexical_token_count"])

        total_prose = sum(prose_words_by_cat.values())
        total_code = sum(code_tokens_by_cat.values())

        prose_gates = {
            k: {
                "collected": prose_words_by_cat[k],
                "target": t,
                "shortfall": max(0, t - prose_words_by_cat[k]),
                "status": "PASS" if prose_words_by_cat[k] >= t else "INCOMPLETE",
            }
            for k, t in PROSE_WORD_TARGETS.items()
        }
        code_gates = {
            k: {
                "collected": code_tokens_by_cat[k],
                "target": t,
                "shortfall": max(0, t - code_tokens_by_cat[k]),
                "status": "PASS" if code_tokens_by_cat[k] >= t else "INCOMPLETE",
            }
            for k, t in CODE_LEXICAL_TOKEN_TARGETS.items()
        }

        quotas_all_met = all(g["status"] == "PASS" for g in prose_gates.values()) and all(
            g["status"] == "PASS" for g in code_gates.values()
        )
        quota_status = "PASS" if quotas_all_met else "INCOMPLETE"

        if structural_status == "PASS" and leakage["status"] == "PASS" and quotas_all_met:
            freeze_status = "FROZEN_FOR_P4"
        elif structural_status == "PASS" and leakage["status"] == "PASS":
            freeze_status = "VALIDATION_PASS_QUOTA_INCOMPLETE"
        else:
            freeze_status = "FAIL"

        split_paths: dict[str, Path] = {}
        split_sha256: dict[str, str] = {}
        for sname in ("train", "validation", "test"):
            sp = self.output_dir / "splits" / f"{sname}.jsonl"
            _atomic_write_jsonl(sp, splits[sname])
            split_paths[sname] = sp
            split_sha256[f"splits/{sname}.jsonl"] = hashlib.sha256(sp.read_bytes()).hexdigest()

        split_counts = {sname: len(splits[sname]) for sname in ("train", "validation", "test")}
        report_payload: dict[str, Any] = {
            "experiment": "StarV_V4-BPE-Exp",
            "phase": "P3_Validation_And_Corpus_Freeze",
            "generated_at": _now_iso(),
            "p2_input_path": str(self.p2_validated_path),
            "freeze_status": freeze_status,
            "gates": {
                "structural_and_utf8": structural_status,
                "protected_isolation_and_960_baseline": isolation_status,
                "cross_split_leakage": leakage["status"],
                "unicode_and_tamil_audit": unicode_audit["status"],
                "p1_corpus_quotas": quota_status,
            },
            "metrics_summary": {
                "validated_records": len(records),
                "validation_errors": len(errors),
                "prose_word_count": total_prose,
                "prose_word_target": TOTAL_NEW_PROSE_WORD_TARGET,
                "code_lexical_token_count": total_code,
                "code_lexical_token_target": TOTAL_CODE_LEXICAL_TOKEN_TARGET,
                "split_record_counts": split_counts,
            },
            "prose_quota_gates": prose_gates,
            "code_quota_gates": code_gates,
            "unicode_audit": unicode_audit,
            "cross_split_leakage_audit": leakage,
            "baseline_segregation": {
                "baseline_records_count": baseline.record_count,
                "baseline_artifacts_count": baseline.artifact_count,
                "zero_overlap_verified": isolation_status == "PASS",
            },
            "protected_checkpoints": checkpoint_digests,
            "errors": errors,
        }
        report_path = self.output_dir / "reports" / "p3_validation_and_leakage_report.json"
        _atomic_write_json(report_path, report_payload)

        manifest_payload: dict[str, Any] = {
            "manifest_version": "3.0",
            "experiment": "StarV_V4-BPE-Exp",
            "phase": "P3_Validation_And_Corpus_Freeze",
            "generated_at": _now_iso(),
            "freeze_status": freeze_status,
            "p2_source_sha256": hashlib.sha256(self.p2_validated_path.read_bytes()).hexdigest()
            if self.p2_validated_path.is_file()
            else None,
            "split_record_counts": split_counts,
            "split_file_sha256": split_sha256,
            "split_documents": {
                sname: sorted({str(r["document_id"]) for r in splits[sname]})
                for sname in ("train", "validation", "test")
            },
        }
        manifest_path = self.output_dir / "manifests" / "p3_split_manifest.json"
        _atomic_write_json(manifest_path, manifest_payload)

        return P3ValidationResult(
            freeze_status=freeze_status,
            structural_status=structural_status,
            isolation_status=isolation_status,
            cross_split_leakage_status=leakage["status"],
            quota_status=quota_status,
            record_count=len(records),
            split_counts=split_counts,
            prose_word_count=total_prose,
            code_lexical_token_count=total_code,
            report_path=report_path,
            manifest_path=manifest_path,
        )


def run_p3_validation_and_splits() -> P3ValidationResult:
    validator = P3Validator()
    return validator.run()


if __name__ == "__main__":
    res = run_p3_validation_and_splits()
    print(
        json.dumps(
            {
                "freeze_status": res.freeze_status,
                "structural_status": res.structural_status,
                "isolation_status": res.isolation_status,
                "cross_split_leakage_status": res.cross_split_leakage_status,
                "quota_status": res.quota_status,
                "record_count": res.record_count,
                "split_counts": res.split_counts,
                "prose_word_count": res.prose_word_count,
                "code_lexical_token_count": res.code_lexical_token_count,
            },
            indent=2,
        )
    )
