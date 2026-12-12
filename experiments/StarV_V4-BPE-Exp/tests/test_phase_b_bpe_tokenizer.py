"""Offline tests for StarV_V4-BPE-Exp Phase B/H BPE tokenizer and evaluator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EXP_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_ROOT.parent.parent
for p in (EXP_ROOT, REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ai_core.llm_tokenizer import StarVByteBPETokenizer
from p2_corpus.isolation import load_baseline_snapshot, verify_protected_checkpoints
from tokenizer import (
    StarVMultilingualCodeBPETokenizer,
    evaluate_against_thresholds,
    measure_subset_metrics,
)


def test_script_aware_pretokenization_keeps_tamil_combining_marks_and_code():
    tok = StarVMultilingualCodeBPETokenizer()
    sample = "தமிழ் எழுத்துக்கள் 247! Let's write: x += 10\n"
    pieces = tok._pretokenize(sample)
    assert "தமிழ்" in pieces
    assert " எழுத்துக்கள்" in pieces
    assert "247" in pieces
    assert "'s" in pieces
    assert "\n" in pieces

    # Roundtrip lossless even before learning merges (pure UTF-8 byte fallback)
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert tok.vocab["<UNK>"] not in ids
    assert tok.decode(ids, skip_special_tokens=True) == sample


def test_deterministic_bpe_training_padding_truncation_and_save_load(tmp_path):
    corpus = [
        "தமிழ் எழுத்துக்கள் 247: அ ஆ இ ஈ உ ஊ எ ஏ ஐ ஒ ஓ ஔ ஃ. தமிழ் படிப்பது எளிது.",
        "Vanakkam! Python apparam Java use panni clean code ezhudhalam.",
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        "SELECT name, score FROM learners WHERE score >= 90;",
    ] * 6

    tok_a = StarVMultilingualCodeBPETokenizer()
    stats_a = tok_a.train(corpus, target_vocab_size=360, min_frequency=2)

    tok_b = StarVMultilingualCodeBPETokenizer()
    stats_b = tok_b.train(corpus, target_vocab_size=360, min_frequency=2)

    assert stats_a == stats_b
    assert tok_a.vocab == tok_b.vocab
    assert tok_a.merges == tok_b.merges
    assert stats_a["merges_learned"] > 0

    out_file = tmp_path / "bpe_tok.json"
    digest = tok_a.save(out_file)
    assert len(digest) == 64

    loaded = StarVMultilingualCodeBPETokenizer.load(out_file)
    assert loaded.vocab == tok_a.vocab
    assert loaded.merges == tok_a.merges

    probe = "தமிழ் எழுத்துக்கள்! def add(a, b): return a + b"
    assert loaded.decode(loaded.encode(probe, add_bos=True, add_eos=True)) == probe
    assert loaded.count_ordinary_tokens(probe) == len(loaded.encode(probe, add_bos=False, add_eos=False))

    trunc = loaded.encode(probe, add_bos=True, add_eos=True, max_length=6, truncation=True)
    assert len(trunc) == 6
    padded = loaded.encode("hi", add_bos=False, add_eos=False, pad_to_length=8)
    assert len(padded) == 8
    assert padded[-1] == loaded.vocab["<PAD>"]


def test_script_aware_bpe_improves_tamil_fertility_over_legacy_v2_on_pilot_text():
    tamil_texts = [
        "தமிழ் எழுத்துக்கள் மொத்தம் 247 ஆகும். உயிர் 12, மெய் 18, உயிர்மெய் 216, ஆய்தம் 1.",
        "தமிழ் மொழியில் வாக்கியம் எழுதுவது மற்றும் படிப்பது மிகவும் தெளிவாக இருக்கும்.",
        "தினசரி தமிழில் பேசும்போது வணக்கம் மற்றும் நன்றி பயன்படுத்துகிறோம்.",
    ] * 8

    pilot_bpe = StarVMultilingualCodeBPETokenizer()
    pilot_bpe.train(tamil_texts, target_vocab_size=450, min_frequency=2)
    m_new = measure_subset_metrics(pilot_bpe, tamil_texts[:3], subset_name="tamil_pilot", measure_fertility=True)

    v2_path = REPO_ROOT / "ai_core" / "starv_llm_v2_tokenizer.json"
    if v2_path.is_file():
        v2_tok = StarVByteBPETokenizer.load(v2_path)
        m_v2 = measure_subset_metrics(v2_tok, tamil_texts[:3], subset_name="tamil_v2", measure_fertility=True)
        assert m_new["fertility"] < m_v2["fertility"]
        assert m_new["unk_tokens"] == 0
        assert m_new["roundtrip_exact_rate"] == 1.0


def test_evaluator_thresholds_fail_closed_on_missing_or_failing_metrics():
    missing = evaluate_against_thresholds(
        {
            "tamil_fertility": None,
            "tanglish_fertility": 2.0,
            "code_bytes_per_token": 2.5,
            "overall_bytes_per_token": 2.8,
        }
    )
    assert missing["overall_status"] == "FAIL_OR_INCOMPLETE"
    assert missing["gates"]["tamil_fertility"]["status"] == "MISSING_OR_INVALID"

    passed = evaluate_against_thresholds(
        {
            "tamil_fertility": 3.1,
            "tanglish_fertility": 2.1,
            "code_bytes_per_token": 2.4,
            "overall_bytes_per_token": 2.9,
            "overall_unk_rate": 0.0,
        }
    )
    assert passed["overall_status"] == "PASS"

    unk_rejected = evaluate_against_thresholds(
        {
            "tamil_fertility": 1.2,
            "tanglish_fertility": 1.5,
            "code_bytes_per_token": 3.2,
            "overall_bytes_per_token": 3.6,
            "overall_unk_rate": 0.08,
        }
    )
    assert unk_rejected["overall_status"] == "FAIL_OR_INCOMPLETE"
    assert unk_rejected["gates"]["overall_unk_rate"]["status"] == "FAIL"


def test_protected_artifacts_and_960_baseline_remain_immutable():
    integrity = verify_protected_checkpoints()
    assert len(integrity) == 3
    snap = load_baseline_snapshot()
    assert snap.record_count == 960
    assert snap.artifact_count == 11
