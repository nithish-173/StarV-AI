"""Isolated unit tests for StarV_V4-BPE-Exp Phase P8 Final Experiment Decision."""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from p8_decision.evaluator import P8DecisionEvaluator


def test_p8_consolidates_gates_and_preserves_champion(tmp_path: Path) -> None:
    p3 = tmp_path / "p3.json"
    p4 = tmp_path / "p4.json"
    p5 = tmp_path / "p5.json"
    p6 = tmp_path / "p6.json"
    p7 = tmp_path / "p7.json"

    p3.write_text(
        json.dumps(
            {
                "freeze_status": "FROZEN_FOR_P4",
                "metrics_summary": {"prose_word_count": 100351, "code_lexical_token_count": 22341},
            }
        ),
        encoding="utf-8",
    )
    p4.write_text(json.dumps({"status": "PRODUCTION_P4_FROZEN", "metrics": {"vocab_size": 16676}}), encoding="utf-8")
    p5.write_text(json.dumps({"p5_decision": "PASS_APPROVED_FOR_LM_EXPERIMENT", "test_split_eval": {"subsets": {}}}), encoding="utf-8")
    p6.write_text(json.dumps({"status": "PRODUCTION_P6_TRAINED", "metrics": {"final_val_loss": 6.76}}), encoding="utf-8")
    p7.write_text(
        json.dumps(
            {
                "p7_decision": "PASS_P7_INDEPENDENT_EVAL_COMPLETE",
                "loss_improved_over_baseline": True,
                "subsets": {"overall": {"cross_entropy_loss": 6.67, "perplexity": 790.7, "bits_per_byte": 1.48}},
            }
        ),
        encoding="utf-8",
    )

    res = P8DecisionEvaluator(
        p3_report_path=p3,
        p4_report_path=p4,
        p5_report_path=p5,
        p6_report_path=p6,
        p7_report_path=p7,
        output_dir=tmp_path / "p8",
    ).evaluate()
    assert res.p8_decision == "EXPERIMENT_PIPELINE_COMPLETE_KEEP_V7_5_CHAMPION_AND_SCALE_P6"
    assert res.promotion_authorized is False
    assert res.champion_checkpoint_preserved is True
    assert res.report_path.is_file()
