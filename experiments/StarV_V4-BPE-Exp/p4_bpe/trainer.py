"""P4 BPE Tokenizer Training Pipeline for StarV_V4-BPE-Exp (fail-closed on P3 freeze gate)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from p2_corpus.isolation import EXP_ROOT, REPO_ROOT, load_baseline_snapshot, verify_protected_checkpoints
from tokenizer import StarVMultilingualCodeBPETokenizer

DEFAULT_P3_REPORT = EXP_ROOT / "p3_corpus" / "reports" / "p3_validation_and_leakage_report.json"
DEFAULT_P3_TRAIN = EXP_ROOT / "p3_corpus" / "splits" / "train.jsonl"
DEFAULT_P4_DIR = EXP_ROOT / "p4_bpe"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".p4_tmp_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


@dataclass(frozen=True, slots=True)
class P4TrainingResult:
    """Result returned by isolated P4 BPE tokenizer training."""

    status: str
    freeze_gate_status: str
    tokenizer_path: Path
    tokenizer_sha256: str
    report_path: Path
    vocab_size: int
    merges_learned: int
    train_records_used: int
    train_utf8_bytes: int


class P4BPETrainer:
    """Trains isolated StarVMultilingualCodeBPETokenizer strictly on P3 train split."""

    def __init__(
        self,
        *,
        p3_report_path: Path = DEFAULT_P3_REPORT,
        p3_train_path: Path = DEFAULT_P3_TRAIN,
        output_dir: Path = DEFAULT_P4_DIR,
        repo_root: Path = REPO_ROOT,
    ) -> None:
        self.p3_report_path = Path(p3_report_path)
        self.p3_train_path = Path(p3_train_path)
        self.output_dir = Path(output_dir)
        self.repo_root = Path(repo_root)

    def train(
        self,
        *,
        target_vocab_size: int = 32768,
        min_frequency: int = 2,
        allow_unfrozen_pilot: bool = False,
    ) -> P4TrainingResult:
        if not self.p3_report_path.is_file():
            raise FileNotFoundError(f"P3 validation report not found: {self.p3_report_path}")
        if not self.p3_train_path.is_file():
            raise FileNotFoundError(f"P3 train split not found: {self.p3_train_path}")

        p3_report = json.loads(self.p3_report_path.read_text(encoding="utf-8"))
        freeze_status = str(p3_report.get("freeze_status", "UNKNOWN"))

        if freeze_status != "FROZEN_FOR_P4" and not allow_unfrozen_pilot:
            raise RuntimeError(
                f"P4 training blocked fail-closed: P3 freeze_status is {freeze_status!r}, "
                "not 'FROZEN_FOR_P4'. Pass allow_unfrozen_pilot=True only for non-production pilot runs."
            )

        texts: list[str] = []
        total_bytes = 0
        for raw_line in self.p3_train_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            rec = json.loads(raw_line)
            txt = rec.get("text")
            if isinstance(txt, str) and txt.strip():
                texts.append(txt)
                total_bytes += len(txt.encode("utf-8", errors="strict"))

        if not texts:
            raise ValueError("P3 train split yielded zero usable training records.")

        tok = StarVMultilingualCodeBPETokenizer()
        train_stats = tok.train(
            texts,
            target_vocab_size=target_vocab_size,
            min_frequency=min_frequency,
        )

        mode_label = "PRODUCTION_P4_FROZEN" if freeze_status == "FROZEN_FOR_P4" else "PILOT_UNFROZEN_NOT_PRODUCTION"
        artifact_name = (
            "starv_v4_bpe_tokenizer.json"
            if freeze_status == "FROZEN_FOR_P4"
            else "starv_v4_bpe_pilot_tokenizer.json"
        )
        tok_path = self.output_dir / "artifacts" / artifact_name
        tok_sha = tok.save(tok_path)

        checkpoint_digests = verify_protected_checkpoints(repo_root=self.repo_root)
        baseline = load_baseline_snapshot()

        report_payload = {
            "experiment": "StarV_V4-BPE-Exp",
            "phase": "P4_BPE_Tokenizer_Training",
            "generated_at": _now_iso(),
            "status": mode_label,
            "p3_freeze_gate": freeze_status,
            "allow_unfrozen_pilot": allow_unfrozen_pilot,
            "config": {
                "target_vocab_size": target_vocab_size,
                "min_frequency": min_frequency,
                "tokenizer_class": "StarVMultilingualCodeBPETokenizer",
            },
            "training_corpus": {
                "p3_train_path": str(self.p3_train_path),
                "p3_train_sha256": hashlib.sha256(self.p3_train_path.read_bytes()).hexdigest(),
                "records_used": len(texts),
                "utf8_bytes": total_bytes,
            },
            "metrics": train_stats,
            "artifact": {
                "tokenizer_path": str(tok_path),
                "tokenizer_sha256": tok_sha,
            },
            "protected_integrity": {
                **checkpoint_digests,
                "baseline_960_count": baseline.record_count,
                "production_tokenizer_modified": False,
            },
        }
        report_path = self.output_dir / "reports" / "p4_training_report.json"
        _atomic_write_json(report_path, report_payload)

        return P4TrainingResult(
            status=mode_label,
            freeze_gate_status=freeze_status,
            tokenizer_path=tok_path,
            tokenizer_sha256=tok_sha,
            report_path=report_path,
            vocab_size=int(train_stats["vocab_size"]),
            merges_learned=int(train_stats["merges_learned"]),
            train_records_used=len(texts),
            train_utf8_bytes=total_bytes,
        )


def run_p4_bpe_training(
    *,
    target_vocab_size: int = 32768,
    min_frequency: int = 2,
    allow_unfrozen_pilot: bool = False,
) -> P4TrainingResult:
    return P4BPETrainer().train(
        target_vocab_size=target_vocab_size,
        min_frequency=min_frequency,
        allow_unfrozen_pilot=allow_unfrozen_pilot,
    )
