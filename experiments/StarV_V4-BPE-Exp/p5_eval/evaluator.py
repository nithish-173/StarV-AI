"""P5 Tokenizer Evaluation on frozen P3 validation/test splits vs legacy StarV tokenizers."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from p2_corpus.isolation import EXP_ROOT, REPO_ROOT
from tokenizer import StarVMultilingualCodeBPETokenizer, evaluate_tokenizer_on_p3_splits

DEFAULT_P4_REPORT = EXP_ROOT / "p4_bpe" / "reports" / "p4_training_report.json"
DEFAULT_P3_TEST = EXP_ROOT / "p3_corpus" / "splits" / "test.jsonl"
DEFAULT_P3_VAL = EXP_ROOT / "p3_corpus" / "splits" / "validation.jsonl"
DEFAULT_P5_DIR = EXP_ROOT / "p5_eval"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".p5_tmp_", suffix=".tmp", dir=str(path.parent))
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
class P5EvaluationResult:
    """Result summary produced by isolated P5 evaluation."""

    p5_decision: str
    candidate_status: str
    candidate_vocab_size: int
    test_overall_bpt: Optional[float]
    test_code_bpt: Optional[float]
    test_tamil_fertility: Optional[float]
    test_tanglish_fertility: Optional[float]
    report_path: Path


class P5Evaluator:
    """Evaluates P4 BPE artifact on disjoint P3 validation & test splits with legacy comparisons."""

    def __init__(
        self,
        *,
        p4_report_path: Path = DEFAULT_P4_REPORT,
        p3_val_path: Path = DEFAULT_P3_VAL,
        p3_test_path: Path = DEFAULT_P3_TEST,
        output_dir: Path = DEFAULT_P5_DIR,
        repo_root: Path = REPO_ROOT,
    ) -> None:
        self.p4_report_path = Path(p4_report_path)
        self.p3_val_path = Path(p3_val_path)
        self.p3_test_path = Path(p3_test_path)
        self.output_dir = Path(output_dir)
        self.repo_root = Path(repo_root)

    def evaluate(self, *, tokenizer_path: Optional[Path] = None) -> P5EvaluationResult:
        if str(self.repo_root) not in sys.path:
            sys.path.insert(0, str(self.repo_root))

        from ai_core.llm_tokenizer import StarVByteBPETokenizer
        from ai_core.word_id_tokenizer import StarVWordIDTokenizer

        p4_meta: dict[str, Any] = {}
        if tokenizer_path is None:
            if not self.p4_report_path.is_file():
                raise FileNotFoundError(f"Missing P4 training report: {self.p4_report_path}")
            p4_meta = json.loads(self.p4_report_path.read_text(encoding="utf-8"))
            tok_path = Path(p4_meta["artifact"]["tokenizer_path"])
        else:
            tok_path = Path(tokenizer_path)

        if not tok_path.is_file():
            raise FileNotFoundError(f"Candidate BPE tokenizer not found: {tok_path}")

        cand_tok = StarVMultilingualCodeBPETokenizer.load(tok_path)
        cand_id = f"p4_bpe_{len(cand_tok.vocab)}"

        val_eval = evaluate_tokenizer_on_p3_splits(
            cand_tok,
            tokenizer_id=f"{cand_id}_val",
            p3_test_path=self.p3_val_path,
        )
        test_eval = evaluate_tokenizer_on_p3_splits(
            cand_tok,
            tokenizer_id=cand_id,
            p3_test_path=self.p3_test_path,
        )

        baselines: list[dict[str, Any]] = []
        v2_tok_path = self.repo_root / "ai_core" / "starv_llm_v2_tokenizer.json"
        if v2_tok_path.is_file():
            baselines.append(
                evaluate_tokenizer_on_p3_splits(
                    StarVByteBPETokenizer.load(v2_tok_path),
                    tokenizer_id="legacy_v2_bpe_4096",
                    p3_test_path=self.p3_test_path,
                )
            )
        s3_tok_path = self.repo_root / "ai_core" / "starv_silver_v4_1_tokenizer.json"
        if s3_tok_path.is_file():
            baselines.append(
                evaluate_tokenizer_on_p3_splits(
                    StarVWordIDTokenizer.load(s3_tok_path),
                    tokenizer_id="silver_v4_1_wordid_250000",
                    p3_test_path=self.p3_test_path,
                )
            )

        p4_status = str(p4_meta.get("status", "UNKNOWN"))
        test_gate = test_eval["threshold_evaluation"]["overall_status"]
        if p4_status == "PRODUCTION_P4_FROZEN" and test_gate == "PASS":
            decision = "PASS_APPROVED_FOR_LM_EXPERIMENT"
        elif test_gate == "PASS":
            decision = "METRICS_PASS_ON_PILOT_AWAITING_FULL_P3_FREEZE"
        else:
            decision = "FAIL_OR_INCOMPLETE"

        subsets = test_eval.get("subsets", {})
        payload = {
            "experiment": "StarV_V4-BPE-Exp",
            "phase": "P5_Tokenizer_Evaluation",
            "generated_at": _now_iso(),
            "p5_decision": decision,
            "p4_source_status": p4_status,
            "candidate_tokenizer_path": str(tok_path),
            "candidate_vocab_size": len(cand_tok.vocab),
            "validation_split_eval": val_eval,
            "test_split_eval": test_eval,
            "legacy_baselines_on_p3_test": baselines,
        }
        report_path = self.output_dir / "reports" / "p5_evaluation_report.json"
        _atomic_write_json(report_path, payload)

        return P5EvaluationResult(
            p5_decision=decision,
            candidate_status=test_gate,
            candidate_vocab_size=len(cand_tok.vocab),
            test_overall_bpt=subsets.get("overall", {}).get("bytes_per_token"),
            test_code_bpt=subsets.get("code", {}).get("bytes_per_token"),
            test_tamil_fertility=subsets.get("tamil", {}).get("fertility"),
            test_tanglish_fertility=subsets.get("tanglish", {}).get("fertility"),
            report_path=report_path,
        )


def run_p5_evaluation(*, tokenizer_path: Optional[Path] = None) -> P5EvaluationResult:
    return P5Evaluator().evaluate(tokenizer_path=tokenizer_path)
