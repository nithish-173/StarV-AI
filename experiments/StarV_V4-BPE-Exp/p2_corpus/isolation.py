"""Baseline corpus immutability checks and protected StarV artifact isolation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

EXP_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_ROOT.parent.parent
BASELINE_CORPUS_DIR = EXP_ROOT / "corpus"
BASELINE_VALIDATED_PATH = BASELINE_CORPUS_DIR / "validated" / "validated_records.jsonl"
P1_REPORT_PATH = EXP_ROOT / "reports" / "p1_implementation_acceptance_report.json"

# Protected repository prefixes that must never be used as P2 corpus sources or modified.
PROTECTED_REPO_PREFIXES = (
    "learning/dataset/",
    "learning/evaluation/",
    "data/",
    "memory/",
    "logs/",
    "backups/",
    "phase1_backup/",
    "experiments/StarV_V4-BPE-Exp/corpus/",
)

PROTECTED_EXACT_PATHS = frozenset(
    {
        "ai_core/semantic_pair_transformer_v7_5.pt",
        "ai_core/semantic_pair_transformer_v7_5_vocabulary.json",
        "ai_core/personal_ai_model.pt",
        "ai_core/starv_llm_v1.pt",
        "ai_core/starv_llm_v2.pt",
        "ai_core/starv_silver_v3.pt",
        "ai_core/starv_silver_v4.pt",
        ".env",
    }
)


class ProtectedIsolationError(PermissionError):
    """Raised when P2 encounters a protected internal path or baseline corpus mutation."""


@dataclass(frozen=True, slots=True)
class BaselineSnapshot:
    """Read-only index of immutable 960 baseline records and artifact digests."""

    record_count: int
    sha256_set: frozenset[str]
    record_id_set: frozenset[str]
    artifact_count: int
    artifact_sha256_map: dict[str, str]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_protected_checkpoints(repo_root: Path = REPO_ROOT, p1_report_path: Path = P1_REPORT_PATH) -> dict[str, str]:
    """Verify protected champion/model checkpoints have not been mutated."""
    results: dict[str, str] = {}
    targets = {
        "v7_5_pt_sha256": repo_root / "ai_core" / "semantic_pair_transformer_v7_5.pt",
        "v7_5_vocab_sha256": repo_root / "ai_core" / "semantic_pair_transformer_v7_5_vocabulary.json",
        "personal_ai_model_pt_sha256": repo_root / "ai_core" / "personal_ai_model.pt",
    }
    expected: dict[str, str] = {}
    if p1_report_path.is_file():
        report = json.loads(p1_report_path.read_text(encoding="utf-8"))
        expected = dict(report.get("protected_integrity", {}))

    for key, path in targets.items():
        if not path.is_file():
            raise ProtectedIsolationError(f"Missing protected checkpoint artifact: {path}")
        actual = _sha256_file(path)
        exp = expected.get(key)
        if exp and actual != exp:
            raise ProtectedIsolationError(
                f"Protected artifact digest mismatch for {path.name}: expected {exp}, got {actual}"
            )
        results[key] = actual
    return results


def load_baseline_snapshot(
    baseline_dir: Path = BASELINE_CORPUS_DIR,
) -> BaselineSnapshot:
    """Load the 960 immutable baseline hashes read-only for strict segregation from P2."""
    if not baseline_dir.is_dir():
        raise ProtectedIsolationError(f"Immutable baseline directory not found: {baseline_dir}")

    artifact_digests: dict[str, str] = {}
    for file_path in sorted(p for p in baseline_dir.rglob("*") if p.is_file()):
        rel = file_path.relative_to(baseline_dir).as_posix()
        artifact_digests[rel] = _sha256_file(file_path)

    validated = baseline_dir / "validated" / "validated_records.jsonl"
    if not validated.is_file():
        raise ProtectedIsolationError(f"Missing baseline validated records file: {validated}")

    sha_set: set[str] = set()
    id_set: set[str] = set()
    count = 0
    with validated.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            count += 1
            if "sha256_raw" in obj and obj["sha256_raw"]:
                sha_set.add(str(obj["sha256_raw"]))
            if "record_id" in obj and obj["record_id"]:
                id_set.add(str(obj["record_id"]))

    if count != 960:
        raise ProtectedIsolationError(f"Expected 960 immutable baseline records, found {count}")

    return BaselineSnapshot(
        record_count=count,
        sha256_set=frozenset(sha_set),
        record_id_set=frozenset(id_set),
        artifact_count=len(artifact_digests),
        artifact_sha256_map=artifact_digests,
    )


def assert_source_not_protected(
    source_path_or_label: str,
    *,
    repo_root: Path = REPO_ROOT,
) -> None:
    """Reject any candidate source residing inside protected StarV paths or baseline corpus."""
    raw = str(source_path_or_label or "").strip()
    if not raw:
        raise ProtectedIsolationError("Source provenance path/label cannot be empty.")

    normalized = raw.replace("\\", "/")
    lowered = normalized.lower()

    # Check direct relative prefixes or repo-resolved paths.
    for prefix in PROTECTED_REPO_PREFIXES:
        if lowered.startswith(prefix.lower()) or f"/{prefix.lower()}" in lowered:
            raise ProtectedIsolationError(f"Protected path disallowed as P2 corpus source: {raw}")

    for exact in PROTECTED_EXACT_PATHS:
        if lowered == exact.lower() or lowered.endswith(f"/{exact.lower()}"):
            raise ProtectedIsolationError(f"Protected file disallowed as P2 corpus source: {raw}")

    # Disallow M3C production / backup / zip archives anywhere.
    for forbidden_marker in (".pt", ".pth", ".ckpt", ".db", ".sqlite", ".m3c"):
        if lowered.endswith(forbidden_marker) or f"{forbidden_marker}" in Path(lowered).name and "m3c" in Path(lowered).name:
            raise ProtectedIsolationError(f"Binary/checkpoint/database artifact disallowed as P2 source: {raw}")

    try:
        candidate = Path(raw)
        if candidate.is_absolute():
            resolved = candidate.resolve()
            repo_resolved = repo_root.resolve()
            try:
                rel = resolved.relative_to(repo_resolved).as_posix()
            except ValueError:
                rel = None
            if rel is not None:
                rel_lower = rel.lower()
                for prefix in PROTECTED_REPO_PREFIXES:
                    if rel_lower.startswith(prefix.lower()):
                        raise ProtectedIsolationError(f"Protected repo path disallowed as P2 source: {rel}")
                if rel_lower in {p.lower() for p in PROTECTED_EXACT_PATHS}:
                    raise ProtectedIsolationError(f"Protected exact path disallowed as P2 source: {rel}")
                if rel_lower.startswith("ai_core/") and Path(rel_lower).suffix in {".pt", ".pth", ".ckpt", ".json"}:
                    raise ProtectedIsolationError(f"Protected model/tokenizer asset disallowed: {rel}")
    except ProtectedIsolationError:
        raise
    except OSError:
        # Descriptive non-filesystem provenance strings (with explicit URL/label verification) reach policy checks cleanly.
        pass


def check_allowed_directories(paths: Iterable[Path], repo_root: Path = REPO_ROOT) -> list[str]:
    """Validate a sequence of input directories before scanning."""
    errors: list[str] = []
    for p in paths:
        try:
            assert_source_not_protected(str(p), repo_root=repo_root)
        except ProtectedIsolationError as exc:
            errors.append(str(exc))
    return errors
