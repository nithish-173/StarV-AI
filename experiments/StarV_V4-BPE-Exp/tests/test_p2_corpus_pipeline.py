"""Verification suite for StarV V4-BPE-Exp P2 Corpus Collection architecture."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EXP_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_ROOT.parent.parent
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from p2_corpus import (  # noqa: E402
    CODE_LEXICAL_TOKEN_TARGETS,
    PROSE_WORD_TARGETS,
    TOTAL_CODE_LEXICAL_TOKEN_TARGET,
    TOTAL_NEW_PROSE_WORD_TARGET,
    CorpusCountError,
    P2CorpusCollector,
    ProtectedIsolationError,
    analyze_code_text,
    analyze_prose_text,
    assert_source_not_protected,
    discover_approved_local_open_sources,
    load_baseline_snapshot,
    verify_protected_checkpoints,
)


def test_p2_quota_targets_and_immutable_baseline():
    assert TOTAL_NEW_PROSE_WORD_TARGET == 100_000
    assert TOTAL_CODE_LEXICAL_TOKEN_TARGET == 20_000
    assert sum(PROSE_WORD_TARGETS.values()) == 100_000
    assert sum(CODE_LEXICAL_TOKEN_TARGETS.values()) == 20_000

    baseline = load_baseline_snapshot()
    assert baseline.record_count == 960
    assert baseline.artifact_count == 11
    assert len(baseline.sha256_set) > 900

    checkpoints = verify_protected_checkpoints()
    assert len(checkpoints) == 3


def test_prose_preserves_spelling_and_detects_tamil_and_tanglish(tmp_path: Path):
    collector = P2CorpusCollector(output_dir=tmp_path / "p2_corpus")

    tamil_text = "தமிழ் எழுத்துகள் கணினி மென்பொருள் செயலிகளில் சரியாக இயங்குகின்றன."
    ok_ta, rec_ta = collector.ingest_record(
        {
            "subcategory": "tamil",
            "origin_type": "original",
            "license_or_permission": "StarV-Original-CC0",
            "source_provenance": "original://starv-p2/tamil-sample",
            "document_id": "orig_ta_doc_001",
            "text": tamil_text,
        }
    )
    assert ok_ta is True
    assert rec_ta.text == tamil_text  # Never mutated or silently re-normalized
    assert rec_ta.script_mix == "Tamil"
    assert rec_ta.prose_word_count == 7
    assert rec_ta.code_lexical_token_count == 0
    assert rec_ta.metadata["tamil_combining_mark_count"] > 0

    tanglish_text = "Intha Python function fast-aa execute aagum, debugging romba easy."
    ok_tg, rec_tg = collector.ingest_record(
        {
            "subcategory": "tanglish",
            "origin_type": "original",
            "license_or_permission": "StarV-Original-CC0",
            "source_provenance": "original://starv-p2/tanglish-sample",
            "document_id": "orig_tg_doc_001",
            "text": tanglish_text,
        }
    )
    assert ok_tg is True
    assert rec_tg.script_mix == "Latin"
    assert rec_tg.prose_word_count == 9
    assert rec_tg.code_lexical_token_count == 0

    # Pure Latin text must be rejected if labeled as "tamil"
    ok_bad_ta, rej_bad_ta = collector.ingest_record(
        {
            "subcategory": "tamil",
            "origin_type": "original",
            "license_or_permission": "StarV-Original-CC0",
            "source_provenance": "original://starv-p2/bad-ta",
            "document_id": "orig_bad_ta",
            "text": "English sentence mislabeled as Tamil.",
        }
    )
    assert ok_bad_ta is False
    assert "Tamil Unicode script" in rej_bad_ta.reason


def test_code_counting_uses_p1_lexer_and_excludes_comments_from_prose(tmp_path: Path):
    collector = P2CorpusCollector(output_dir=tmp_path / "p2_corpus")

    python_src = "# Comment prose words never enter prose count\ndef add(a, b):\n    return a + b\n"
    ok_py, rec_py = collector.ingest_record(
        {
            "subcategory": "python",
            "code_language": "python",
            "origin_type": "original",
            "license_or_permission": "StarV-Original-MIT",
            "source_provenance": "original://starv-p2/code/add.py",
            "document_id": "orig_py_001",
            "text": python_src,
        }
    )
    assert ok_py is True
    assert rec_py.domain == "code"
    assert rec_py.prose_word_count == 0
    assert rec_py.code_lexical_token_count == 12
    assert rec_py.metadata["separated_comment_words"] == 7

    pseudo_src = "ALGORITHM SumList(arr):\n  SET total = 0\n  RETURN total\n"
    ok_ps, rec_ps = collector.ingest_record(
        {
            "subcategory": "algorithms_pseudocode",
            "code_language": "pseudocode",
            "origin_type": "original",
            "license_or_permission": "StarV-Original-MIT",
            "source_provenance": "original://starv-p2/code/sum.pseudo",
            "document_id": "orig_pseudo_001",
            "text": pseudo_src,
        }
    )
    assert ok_ps is True
    assert rec_ps.code_lexical_token_count > 0
    assert rec_ps.metadata["grammar_version"] == "pseudo_v1.0"


def test_source_policy_and_protected_isolation_fail_closed(tmp_path: Path):
    collector = P2CorpusCollector(output_dir=tmp_path / "p2_corpus")

    for forbidden_origin in ("web_scraping", "external_api", "unknown_license", "private_conversation", "starv_protected_internal"):
        ok, rej = collector.ingest_record(
            {
                "subcategory": "english_general_knowledge_communication",
                "origin_type": forbidden_origin,
                "license_or_permission": "MIT",
                "source_provenance": "https://example.invalid/item",
                "document_id": f"bad_{forbidden_origin}",
                "text": "Sample disallowed text.",
            }
        )
        assert ok is False
        assert "prohibited" in rej.reason.lower()

    for protected_path in (
        str(REPO_ROOT / "learning" / "dataset" / "starv_llm_v2_summary.json"),
        str(REPO_ROOT / "ai_core" / "semantic_pair_transformer_v7_5.pt"),
        str(REPO_ROOT / "experiments" / "StarV_V4-BPE-Exp" / "corpus" / "validated" / "validated_records.jsonl"),
        "data/personal_ai_users.db",
    ):
        with pytest.raises(ProtectedIsolationError):
            assert_source_not_protected(protected_path)

        ok, rej = collector.ingest_record(
            {
                "subcategory": "english_science_technology",
                "origin_type": "open_license_technical",
                "license_or_permission": "MIT",
                "source_provenance": protected_path,
                "document_id": "protected_probe",
                "text": "Should fail closed before counting.",
            }
        )
        assert ok is False


def test_baseline_dedup_strict_utf8_and_near_duplicate_review(tmp_path: Path):
    collector = P2CorpusCollector(output_dir=tmp_path / "p2_corpus", near_duplicate_threshold=0.7)

    # Pull first record verbatim from the immutable 960 baseline -> must be rejected as baseline duplicate!
    baseline_first = json.loads(
        (EXP_ROOT / "corpus" / "validated" / "validated_records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    ok_dup, rej_dup = collector.ingest_record(
        {
            "subcategory": "cs_technical_explanations",
            "origin_type": "open_license_technical",
            "license_or_permission": "PSF-2.0",
            "source_provenance": "replayed://baseline_record_00001",
            "document_id": "replay_001",
            "text": baseline_first["text"],
        }
    )
    assert ok_dup is False
    assert "immutable_960_baseline" in rej_dup.reason

    # Invalid surrogate UTF-8 rejected cleanly
    with pytest.raises(CorpusCountError):
        analyze_prose_text("Bad surrogate: \ud800")

    # Unsupported code dialect fails closed
    with pytest.raises(CorpusCountError):
        analyze_code_text("SELECT 1;", "sql", dialect="oracle_unsupported")

    # Near duplicate flagged cleanly
    ok1, rec1 = collector.ingest_record(
        {
            "subcategory": "reasoning_instructions",
            "origin_type": "original",
            "license_or_permission": "StarV-Original-CC0",
            "source_provenance": "original://starv-p2/reason/1",
            "document_id": "reason_001",
            "text": "First verify inputs, then execute the deterministic parser, and finally validate all output offsets cleanly.",
        }
    )
    ok2, rec2 = collector.ingest_record(
        {
            "subcategory": "reasoning_instructions",
            "origin_type": "original",
            "license_or_permission": "StarV-Original-CC0",
            "source_provenance": "original://starv-p2/reason/2",
            "document_id": "reason_002",
            "text": "First verify inputs, then execute the deterministic parser, and finally validate every output offsets cleanly.",
        }
    )
    assert ok1 is True and ok2 is True
    assert rec2.near_duplicate_warning is not None
    assert rec2.near_duplicate_warning["nearest_record_id"] == rec1.record_id


def test_user_directory_ingestion_and_atomic_reporting(tmp_path: Path):
    user_src = tmp_path / "user_tamil_pack"
    user_src.mkdir()
    (user_src / "notes.txt").write_text(
        "தமிழ் மொழி இலக்கணம் மற்றும் கணினி மொழியியல் பற்றிய குறிப்புகள்.\n\nஇரண்டாவது பத்தி தமிழ் சொற்கள் கொண்டது.\n",
        encoding="utf-8",
    )
    (user_src / "bad_bytes.txt").write_bytes(b"\xff\xfe\xfd invalid utf8")

    collector = P2CorpusCollector(output_dir=tmp_path / "p2_out")
    stats = collector.ingest_user_directory(
        user_src,
        origin_type="user_supplied_verified",
        license_or_permission="User-Verified-CC-BY-4.0",
        subcategory="tamil",
        chunk_max_words=8,
    )
    assert stats["files_scanned"] == 2
    assert stats["accepted_records"] == 2
    assert stats["rejected_records"] == 1

    paths = collector.write_artifacts()
    report = json.loads(paths["report"].read_text(encoding="utf-8"))
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))

    for key in ("prose_word_count", "code_lexical_token_count", "bpe_token_count", "record_count", "utf8_byte_count"):
        assert key in report["metrics_summary"]

    assert report["metrics_summary"]["prose_word_count"] == 13
    assert report["metrics_summary"]["code_lexical_token_count"] == 0
    assert report["baseline_segregation"]["baseline_records_count"] == 960
    assert report["baseline_segregation"]["baseline_immutable_verified"] is True
    assert manifest["metrics_summary"]["record_count"] == 2

    discovered = discover_approved_local_open_sources()
    assert any(src["license"] == "PSF-2.0" for src in discovered)
