"""Stage 7 golden-fixture and P1 V1.3 reproducibility validation suite."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

EXP_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_ROOT.parent.parent
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from lexer import (  # noqa: E402
    ValidationStatus,
    analyze_source,
    count_code_lexical_tokens,
    verify_environment_lock,
)
from lexer.adapters import (  # noqa: E402
    ADAPTER_SPECS,
    FORBIDDEN_SESSION_LEXERS,
)
from lexer.env_guard import EnvironmentLockError  # noqa: E402
from lexer.offsets import validate_complete_reconstruction  # noqa: E402


def _load_all_fixtures() -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    for p in sorted((EXP_ROOT / "fixtures").rglob("fixtures.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        for fx in data["fixtures"]:
            out.append((fx["fixture_id"], fx))
    return out


ALL_FIXTURES = _load_all_fixtures()


def test_environment_lock_and_pinning():
    lock = verify_environment_lock()
    assert lock["runtime"]["python_version"] == "3.12.9"
    assert lock["dependencies"]["Pygments"]["pinned_version"] == "2.21.0"


def test_environment_lock_fails_closed_on_drift(tmp_path):
    bad_lock = tmp_path / "bad_lock.json"
    bad_lock.write_text(
        json.dumps({"runtime": {"python_version": "3.11.0"}, "dependencies": {"Pygments": {"pinned_version": "2.21.0"}}}),
        encoding="utf-8",
    )
    with pytest.raises(EnvironmentLockError):
        verify_environment_lock(bad_lock)


def test_no_forbidden_session_lexers_registered():
    import pygments.lexers

    for lang, spec in ADAPTER_SPECS.items():
        cls_name = pygments.lexers.get_lexer_by_name(spec.pygments_name).__class__.__name__
        assert cls_name not in FORBIDDEN_SESSION_LEXERS, f"{lang} resolved to forbidden {cls_name}"


@pytest.mark.parametrize("fixture_id,fx", ALL_FIXTURES, ids=[fid for fid, _ in ALL_FIXTURES])
def test_golden_fixture(fixture_id: str, fx: dict):
    tr_mode = bool(fx.get("transcript_mode", False))
    res1 = analyze_source(fx["source"], fx["language"], dialect=fx.get("dialect"), transcript_mode=tr_mode)
    res2 = analyze_source(fx["source"], fx["language"], dialect=fx.get("dialect"), transcript_mode=tr_mode)

    # 1. Determinism
    assert res1 == res2, f"{fixture_id}: non-deterministic output"

    # 2. Status & Metadata version tags
    assert res1.validation_status.value == fx["expected_status"], f"{fixture_id}: diags={res1.diagnostics}"
    assert res1.lexer_version == fx["expected_lexer_version"]
    assert res1.grammar_version == fx["expected_grammar_version"]
    assert res1.normalization_version == fx["expected_normalization_version"]
    assert res1.prose_word_count == fx["expected_prose_word_count"]
    assert res1.code_lexical_token_count == fx["expected_code_lexical_token_count"]

    if res1.validation_status == ValidationStatus.PASS:
        # 3. Offsets & Full Reconstruction
        assert res1.source_offset_validation == ValidationStatus.PASS
        assert res1.classification_validation == ValidationStatus.PASS
        rec_st, rec_errs = validate_complete_reconstruction(fx["source"], res1.complete_spans)
        assert rec_st == ValidationStatus.PASS, rec_errs

        # 4. Region classification presence
        present_regions = {f.region.value for f in res1.complete_spans if not f.is_whitespace}
        for exp_reg in fx["expected_classification"]:
            assert exp_reg in present_regions, f"{fixture_id}: missing expected region {exp_reg} in {present_regions}"

        # 5. Exact canonical token sequence checks
        actual_list = [
            {"category": t.category.value, "text": t.text, "start": t.start, "end": t.end}
            for t in res1.canonical_tokens
        ]
        if "expected_tokens" in fx:
            assert actual_list == fx["expected_tokens"], f"{fixture_id}: token mismatch"
        elif "expected_tokens_prefix" in fx:
            pref = fx["expected_tokens_prefix"]
            assert actual_list[: len(pref)] == pref


@pytest.mark.parametrize(
    "src",
    [
        'f"hello {name}"',
        'f"{{lit}} {x + 1}"',
        "-2.5",
        'விலை = 10 + 2.5 # cmt\ns = "hello world"',
        'r"raw\\n" + """triple"""',
        "f\"outer {f'in {y}'}\"",
    ],
)
def test_python_stdlib_and_fallback_identical_canonical_output(src: str):
    r_std = analyze_source(src, "python", force_python_fallback=False)
    r_fb = analyze_source(src, "python", force_python_fallback=True)
    assert r_std.validation_status == ValidationStatus.PASS
    assert r_fb.validation_status == ValidationStatus.PASS
    assert r_std.canonical_tokens == r_fb.canonical_tokens


def test_fail_closed_unsupported_and_invalid_inputs():
    r_unk = analyze_source("x = 1", "brainfuck")
    assert r_unk.validation_status == ValidationStatus.UNSUPPORTED
    assert r_unk.code_lexical_token_count is None

    r_sql_missing = analyze_source("SELECT 1;", "sql", dialect=None)
    assert r_sql_missing.validation_status == ValidationStatus.UNSUPPORTED

    r_bad_uni = analyze_source("\ud800", "python")
    assert r_bad_uni.validation_status == ValidationStatus.INVALID_INPUT

    with pytest.raises(ValueError):
        count_code_lexical_tokens("x := @bad", "pseudocode")


def test_protected_corpus_and_v75_integrity():
    corpus_files = sorted(p for p in (EXP_ROOT / "corpus").rglob("*") if p.is_file())
    assert len(corpus_files) == 11
    v75_pt = REPO_ROOT / "ai_core" / "semantic_pair_transformer_v7_5.pt"
    v75_voc = REPO_ROOT / "ai_core" / "semantic_pair_transformer_v7_5_vocabulary.json"
    assert hashlib.sha256(v75_pt.read_bytes()).hexdigest() == "3c74efc5c68ec7eea311716463b90f044a21051efe5df6afa9bda4ec59de924e"
    assert hashlib.sha256(v75_voc.read_bytes()).hexdigest() == "e111afac75b38bb810ca4ec9a1d9eff6c88cb78ced368c1361c3f2f18cb6d49b"
