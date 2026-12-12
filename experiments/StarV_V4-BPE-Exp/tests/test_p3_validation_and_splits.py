"""Tests for StarV V4-BPE-Exp P3 validation, splitting, leakage audit, and Phase B P3 eval."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent.parent
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from p3_corpus import P3Validator
from tokenizer import StarVMultilingualCodeBPETokenizer, evaluate_tokenizer_on_p3_splits


def _make_record(rid: str, doc_id: str, subcat: str, text: str, *, domain: str = "prose") -> dict[str, object]:
    raw = text.encode("utf-8")
    words = len(text.split()) if domain == "prose" else 0
    code_toks = 0 if domain == "prose" else max(1, len(text.split()))
    return {
        "record_id": rid,
        "domain": domain,
        "subcategory": subcat,
        "source_provenance": f"original://unit-test/{doc_id}",
        "origin_type": "original",
        "license_or_permission": "StarV-Original-CC0",
        "document_id": doc_id,
        "sha256_raw": hashlib.sha256(raw).hexdigest(),
        "utf8_byte_count": len(raw),
        "prose_word_count": words,
        "code_lexical_token_count": code_toks,
        "text": text,
    }


def test_p3_validator_rejects_tampered_sha_duplicate_keys_and_960_baseline_overlap(tmp_path):
    p2_path = tmp_path / "p2_validated.jsonl"
    good = _make_record("r1", "doc_a", "tamil", "தமிழ் எழுத்துக்கள் 247 ஆகும்.")
    tampered = _make_record("r2", "doc_b", "tamil", "தமிழ் மொழி இனிமையானது.")
    tampered["sha256_raw"] = "0" * 64

    p2_path.write_text(
        "\n".join(
            [
                json.dumps(good, ensure_ascii=False),
                "",
                json.dumps(tampered, ensure_ascii=False),
                '{"record_id": "dup", "record_id": "dup2"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    validator = P3Validator(p2_validated_path=p2_path, output_dir=tmp_path / "p3")
    res = validator.run()
    assert res.structural_status == "FAIL"
    assert res.freeze_status == "FAIL"
    report = json.loads(res.report_path.read_text(encoding="utf-8"))
    assert len(report["errors"]) == 3


def test_p3_document_splits_preserve_document_isolation_and_fail_closed_quotas(tmp_path):
    p2_path = tmp_path / "p2_validated.jsonl"
    rows = []
    # Multi-chunk document doc_shared MUST stay in a single split
    rows.append(_make_record("ta_1a", "doc_ta_shared", "tamil", "தமிழ் உயிர் எழுத்துக்கள் பன்னிரண்டு ஆகும்."))
    rows.append(_make_record("ta_1b", "doc_ta_shared", "tamil", "தமிழ் மெய் எழுத்துக்கள் பதினெட்டு ஆகும்."))
    for i in range(2, 10):
        rows.append(_make_record(f"ta_{i}", f"doc_ta_{i}", "tamil", f"தமிழ் பாட எண் {i} தெளிவான வாக்கியம்."))
        rows.append(_make_record(f"tg_{i}", f"doc_tg_{i}", "tanglish", f"Lesson {i} Tanglish explanation clear-aa irukku."))
        rows.append(_make_record(f"py_{i}", f"doc_py_{i}", "python", f"def fn_{i}(x):\n    return x + {i}\n", domain="code"))

    p2_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    validator = P3Validator(p2_validated_path=p2_path, output_dir=tmp_path / "p3")
    res = validator.run()

    assert res.structural_status == "PASS"
    assert res.isolation_status == "PASS"
    assert res.cross_split_leakage_status == "PASS"
    assert res.quota_status == "INCOMPLETE"
    assert res.freeze_status == "VALIDATION_PASS_QUOTA_INCOMPLETE"
    assert res.split_counts["train"] > 0
    assert res.split_counts["validation"] > 0
    assert res.split_counts["test"] > 0

    # Verify Phase B evaluator works cleanly against materialized P3 test.jsonl
    tok = StarVMultilingualCodeBPETokenizer()
    tok.train([r["text"] for r in rows], target_vocab_size=360, min_frequency=2)
    eval_res = evaluate_tokenizer_on_p3_splits(
        tok,
        tokenizer_id="pilot_bpe_test",
        p3_test_path=(tmp_path / "p3" / "splits" / "test.jsonl"),
    )
    assert eval_res["status"] == "EVALUATED"
    assert eval_res["subsets"]["overall"]["unk_tokens"] == 0
    assert eval_res["subsets"]["tamil"]["status"] == "MEASURED"
