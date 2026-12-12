"""Tests for isolated P4 BPE Training and P5 Tokenizer Evaluation in StarV_V4-BPE-Exp."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EXP_ROOT = Path(__file__).resolve().parent.parent
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from p3_corpus import P3Validator
from p4_bpe import P4BPETrainer
from p5_eval import P5Evaluator


def test_p4_blocks_production_training_when_p3_not_frozen(tmp_path):
    p3_report = tmp_path / "p3_report.json"
    p3_train = tmp_path / "train.jsonl"
    p3_report.write_text(json.dumps({"freeze_status": "VALIDATION_PASS_QUOTA_INCOMPLETE"}), encoding="utf-8")
    p3_train.write_text(json.dumps({"text": "Hello world sample text."}) + "\n", encoding="utf-8")

    trainer = P4BPETrainer(p3_report_path=p3_report, p3_train_path=p3_train, output_dir=tmp_path / "p4")
    with pytest.raises(RuntimeError, match="P4 training blocked fail-closed"):
        trainer.train(target_vocab_size=320, min_frequency=2, allow_unfrozen_pilot=False)


def test_p4_and_p5_execute_cleanly_in_pilot_mode_and_frozen_mode(tmp_path):
    p3_report = tmp_path / "p3_report.json"
    p3_train = tmp_path / "train.jsonl"
    p3_val = tmp_path / "val.jsonl"
    p3_test = tmp_path / "test.jsonl"

    p3_report.write_text(json.dumps({"freeze_status": "VALIDATION_PASS_QUOTA_INCOMPLETE"}), encoding="utf-8")
    train_rows = [
        {"domain": "prose", "subcategory": "tamil", "text": "தமிழ் எழுத்துக்கள் 247: அ ஆ இ ஈ உ ஊ எ ஏ ஐ ஒ ஓ ஔ ஃ."},
        {"domain": "prose", "subcategory": "tanglish", "text": "Vanakkam! Naan nalla irukken, python code easy-aa padikkalam."},
        {"domain": "code", "subcategory": "python", "text": "def compute_sum(items):\n    return sum(int(x) for x in items)\n"},
    ] * 6
    test_rows = [
        {"domain": "prose", "subcategory": "tamil", "text": "தமிழ் எழுத்துக்கள் படிக்க எளிமை."},
        {"domain": "prose", "subcategory": "tanglish", "text": "Python code apparam tamil letters easy."},
        {"domain": "code", "subcategory": "python", "text": "def square(n):\n    return n * n\n"},
    ]
    p3_train.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    p3_val.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows) + "\n", encoding="utf-8")
    p3_test.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows) + "\n", encoding="utf-8")

    # Pilot mode runs without raising and produces non-production artifact
    p4 = P4BPETrainer(p3_report_path=p3_report, p3_train_path=p3_train, output_dir=tmp_path / "p4")
    p4_res = p4.train(target_vocab_size=400, min_frequency=2, allow_unfrozen_pilot=True)
    assert p4_res.status == "PILOT_UNFROZEN_NOT_PRODUCTION"
    assert p4_res.tokenizer_path.name == "starv_v4_bpe_pilot_tokenizer.json"
    assert p4_res.vocab_size > 263

    # P5 evaluates P4 artifact cleanly on validation & test splits
    p5 = P5Evaluator(
        p4_report_path=p4_res.report_path,
        p3_val_path=p3_val,
        p3_test_path=p3_test,
        output_dir=tmp_path / "p5",
    )
    p5_res = p5.evaluate()
    assert p5_res.report_path.is_file()
    assert p5_res.test_code_bpt is not None and p5_res.test_code_bpt > 0
    assert p5_res.p5_decision != "PASS_APPROVED_FOR_LM_EXPERIMENT"

    # Frozen mode succeeds cleanly when P3 freeze_status == FROZEN_FOR_P4
    p3_report.write_text(json.dumps({"freeze_status": "FROZEN_FOR_P4"}), encoding="utf-8")
    p4_prod = p4.train(target_vocab_size=400, min_frequency=2, allow_unfrozen_pilot=False)
    assert p4_prod.status == "PRODUCTION_P4_FROZEN"
    assert p4_prod.tokenizer_path.name == "starv_v4_bpe_tokenizer.json"
