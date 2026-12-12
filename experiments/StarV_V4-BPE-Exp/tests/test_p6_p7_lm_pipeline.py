"""Isolated tests for Phase P6 LM training and Phase P7 independent evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from p6_lm.trainer import P6LMConfig, P6LMTrainer
from p7_eval.evaluator import P7Evaluator
from tokenizer import StarVMultilingualCodeBPETokenizer


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_p6_blocks_fail_closed_when_p5_not_approved(tmp_path: Path) -> None:
    p3_rep = tmp_path / "p3_report.json"
    p5_rep = tmp_path / "p5_report.json"
    p3_train = tmp_path / "train.jsonl"
    p3_val = tmp_path / "val.jsonl"

    p3_rep.write_text(json.dumps({"freeze_status": "FROZEN_FOR_P4"}), encoding="utf-8")
    p5_rep.write_text(json.dumps({"p5_decision": "FAIL_OR_INCOMPLETE"}), encoding="utf-8")
    _write_jsonl(p3_train, [{"document_id": "d1", "text": "hello world python def foo(): return 1"}])
    _write_jsonl(p3_val, [{"document_id": "d2", "text": "hello world python def bar(): return 2"}])

    trainer = P6LMTrainer(
        p3_report_path=p3_rep,
        p3_train_path=p3_train,
        p3_val_path=p3_val,
        p5_report_path=p5_rep,
        output_dir=tmp_path / "p6_out",
    )
    with pytest.raises(RuntimeError, match="P5 decision"):
        trainer.train(allow_unapproved_pilot=False)


def test_p6_and_p7_end_to_end_isolated_mini_pipeline(tmp_path: Path) -> None:
    texts = [
        "HTTP cookies store session tokens cleanly across web requests and browser tabs.",
        "def factorial(n): return 1 if n <= 1 else n * factorial(n - 1)",
        "தமிழ் மொழி இலக்கணம் தெளிவான சொல் அமைப்பைக் கொண்டுள்ளது.",
        "Python virtual environments keep project dependencies clean and isolated.",
    ] * 6

    tok = StarVMultilingualCodeBPETokenizer()
    tok.train(texts, target_vocab_size=512, min_frequency=2)
    tok_path = tmp_path / "mini_tok.json"
    tok.save(tok_path)

    p3_rep = tmp_path / "p3_report.json"
    p5_rep = tmp_path / "p5_report.json"
    p3_train = tmp_path / "train.jsonl"
    p3_val = tmp_path / "val.jsonl"
    p3_test = tmp_path / "test.jsonl"

    p3_rep.write_text(json.dumps({"freeze_status": "FROZEN_FOR_P4"}), encoding="utf-8")
    p5_rep.write_text(
        json.dumps(
            {
                "p5_decision": "PASS_APPROVED_FOR_LM_EXPERIMENT",
                "candidate_tokenizer_path": str(tok_path),
            }
        ),
        encoding="utf-8",
    )
    _write_jsonl(
        p3_train,
        [{"document_id": f"tr_{i}", "domain": "prose", "subcategory": "tamil", "text": t} for i, t in enumerate(texts)],
    )
    _write_jsonl(
        p3_val,
        [
            {"document_id": "va_1", "domain": "prose", "subcategory": "tamil", "text": texts[0] + " " + texts[2]},
            {"document_id": "va_2", "domain": "code", "subcategory": "python", "text": texts[1] + " " + texts[3]},
        ],
    )
    _write_jsonl(
        p3_test,
        [
            {"document_id": "te_1", "domain": "prose", "subcategory": "tamil", "text": texts[2]},
            {"document_id": "te_2", "domain": "prose", "subcategory": "tanglish", "text": texts[3]},
            {"document_id": "te_3", "domain": "code", "subcategory": "python", "text": texts[1]},
        ],
    )

    p6_dir = tmp_path / "p6_lm"
    trainer = P6LMTrainer(
        p3_report_path=p3_rep,
        p3_train_path=p3_train,
        p3_val_path=p3_val,
        p5_report_path=p5_rep,
        output_dir=p6_dir,
    )
    cfg = P6LMConfig(
        context_length=32,
        embedding_size=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_size=128,
        epochs=3,
        batch_size=4,
        learning_rate=2e-3,
    )
    p6_res = trainer.train(config=cfg)
    assert p6_res.status == "PRODUCTION_P6_TRAINED"
    assert p6_res.checkpoint_path.is_file()
    assert p6_res.final_val_loss < p6_res.initial_val_loss

    p7_dir = tmp_path / "p7_eval"
    evaluator = P7Evaluator(
        p6_report_path=p6_res.report_path,
        p3_test_path=p3_test,
        output_dir=p7_dir,
    )
    p7_res = evaluator.evaluate()
    assert p7_res.p7_decision == "PASS_P7_INDEPENDENT_EVAL_COMPLETE"
    assert p7_res.loss_improved_over_baseline is True
    assert p7_res.report_path.is_file()
