"""P8 Final Experiment Decision Report for StarV_V4-BPE-Exp (P1..P7 evidence consolidation)."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from p2_corpus.isolation import EXP_ROOT, REPO_ROOT, load_baseline_snapshot, verify_protected_checkpoints

DEFAULT_P3_REPORT = EXP_ROOT / "p3_corpus" / "reports" / "p3_validation_and_leakage_report.json"
DEFAULT_P4_REPORT = EXP_ROOT / "p4_bpe" / "reports" / "p4_training_report.json"
DEFAULT_P5_REPORT = EXP_ROOT / "p5_eval" / "reports" / "p5_evaluation_report.json"
DEFAULT_P6_REPORT = EXP_ROOT / "p6_lm" / "reports" / "p6_training_report.json"
DEFAULT_P7_REPORT = EXP_ROOT / "p7_eval" / "reports" / "p7_evaluation_report.json"
DEFAULT_P8_DIR = EXP_ROOT / "p8_decision"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".p8_tmp_", suffix=".tmp", dir=str(path.parent))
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
class P8DecisionResult:
    """Consolidated final gate summary across StarV_V4-BPE-Exp P1..P7."""

    p8_decision: str
    promotion_authorized: bool
    champion_checkpoint_preserved: bool
    p3_freeze_status: str
    p5_decision: str
    p6_status: str
    p7_decision: str
    report_path: Path


class P8DecisionEvaluator:
    """Evaluates P3..P7 reports and emits the auditable P8 final decision."""

    def __init__(
        self,
        *,
        p3_report_path: Path = DEFAULT_P3_REPORT,
        p4_report_path: Path = DEFAULT_P4_REPORT,
        p5_report_path: Path = DEFAULT_P5_REPORT,
        p6_report_path: Path = DEFAULT_P6_REPORT,
        p7_report_path: Path = DEFAULT_P7_REPORT,
        output_dir: Path = DEFAULT_P8_DIR,
        repo_root: Path = REPO_ROOT,
    ) -> None:
        self.p3_report_path = Path(p3_report_path)
        self.p4_report_path = Path(p4_report_path)
        self.p5_report_path = Path(p5_report_path)
        self.p6_report_path = Path(p6_report_path)
        self.p7_report_path = Path(p7_report_path)
        self.output_dir = Path(output_dir)
        self.repo_root = Path(repo_root)

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"Required phase report missing: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def evaluate(self) -> P8DecisionResult:
        p3 = self._load_json(self.p3_report_path)
        p4 = self._load_json(self.p4_report_path)
        p5 = self._load_json(self.p5_report_path)
        p6 = self._load_json(self.p6_report_path)
        p7 = self._load_json(self.p7_report_path)

        p3_freeze = str(p3.get("freeze_status", "UNKNOWN"))
        p4_status = str(p4.get("status", "UNKNOWN"))
        p5_decision = str(p5.get("p5_decision", "UNKNOWN"))
        p6_status = str(p6.get("status", "UNKNOWN"))
        p7_decision = str(p7.get("p7_decision", "UNKNOWN"))

        all_gates_passed = (
            p3_freeze == "FROZEN_FOR_P4"
            and p4_status == "PRODUCTION_P4_FROZEN"
            and p5_decision == "PASS_APPROVED_FOR_LM_EXPERIMENT"
            and p6_status == "PRODUCTION_P6_TRAINED"
            and p7_decision == "PASS_P7_INDEPENDENT_EVAL_COMPLETE"
            and bool(p7.get("loss_improved_over_baseline"))
        )

        # Conservative scientific gate: preserve V7.5 champion unless scaled P6 perplexity
        # & downstream qualitative benchmarks outperform the current production system.
        test_ppl = p7.get("subsets", {}).get("overall", {}).get("perplexity")
        if all_gates_passed:
            p8_decision = (
                "EXPERIMENT_PIPELINE_COMPLETE_KEEP_V7_5_CHAMPION_AND_SCALE_P6"
                if (test_ppl is None or float(test_ppl) > 50.0)
                else "CANDIDATE_READY_FOR_CHAMPION_REVIEW"
            )
        else:
            p8_decision = "HOLD_INCOMPLETE_GATES"

        checkpoint_digests = verify_protected_checkpoints(repo_root=self.repo_root)
        baseline = load_baseline_snapshot()

        p3_metrics = p3.get("metrics_summary") or p3.get("counts") or {}
        payload = {
            "experiment": "StarV_V4-BPE-Exp",
            "phase": "P8_Final_Experiment_Decision",
            "generated_at": _now_iso(),
            "p8_decision": p8_decision,
            "promotion_authorized": False,
            "champion_checkpoint": "ai_core/semantic_pair_transformer_v7_5.pt",
            "phase_gates": {
                "P3_corpus_freeze": p3_freeze,
                "P4_bpe_training": p4_status,
                "P5_tokenizer_eval": p5_decision,
                "P6_lm_training": p6_status,
                "P7_independent_eval": p7_decision,
            },
            "key_metrics": {
                "p3_prose_words": p3_metrics.get("prose_word_count"),
                "p3_code_tokens": p3_metrics.get("code_lexical_token_count"),
                "p4_vocab_size": p4.get("metrics", {}).get("vocab_size"),
                "p5_test_tamil_fertility": p5.get("test_split_eval", {}).get("subsets", {}).get("tamil", {}).get("fertility"),
                "p5_test_tanglish_fertility": p5.get("test_split_eval", {}).get("subsets", {}).get("tanglish", {}).get("fertility"),
                "p5_test_code_bpt": p5.get("test_split_eval", {}).get("subsets", {}).get("code", {}).get("bytes_per_token"),
                "p5_test_overall_bpt": p5.get("test_split_eval", {}).get("subsets", {}).get("overall", {}).get("bytes_per_token"),
                "p6_final_val_loss": p6.get("metrics", {}).get("final_val_loss"),
                "p7_test_loss": p7.get("subsets", {}).get("overall", {}).get("cross_entropy_loss"),
                "p7_test_perplexity": test_ppl,
                "p7_test_bits_per_byte": p7.get("subsets", {}).get("overall", {}).get("bits_per_byte"),
            },
            "protected_integrity": {
                **checkpoint_digests,
                "baseline_960_count": baseline.record_count,
                "production_models_modified": False,
            },
        }
        report_path = self.output_dir / "reports" / "p8_final_decision_report.json"
        _atomic_write_json(report_path, payload)

        return P8DecisionResult(
            p8_decision=p8_decision,
            promotion_authorized=False,
            champion_checkpoint_preserved=True,
            p3_freeze_status=p3_freeze,
            p5_decision=p5_decision,
            p6_status=p6_status,
            p7_decision=p7_decision,
            report_path=report_path,
        )


def run_p8_decision() -> P8DecisionResult:
    return P8DecisionEvaluator().evaluate()
