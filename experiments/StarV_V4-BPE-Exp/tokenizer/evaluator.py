"""Read-only tokenizer measurement and P1 threshold evaluator for StarV Phase B."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Optional

from p2_corpus.counters import count_prose_words
from p2_corpus.isolation import BASELINE_VALIDATED_PATH, REPO_ROOT

P1_THRESHOLDS: MappingProxyType[str, tuple[str, float]] = MappingProxyType(
    {
        "tamil_fertility": ("<=", 3.2),
        "tanglish_fertility": ("<=", 2.3),
        "code_bytes_per_token": (">=", 2.2),
        "overall_bytes_per_token": (">=", 2.6),
    }
)

# Clearly marked diagnostic-only probes used strictly to measure legacy vs BPE
# behavior when local Tamil/Tanglish P2 corpora are not yet populated.
DIAGNOSTIC_TAMIL_PROBES: tuple[str, ...] = (
    "தமிழ் எழுத்துக்கள் மொத்தம் 247 ஆகும்; அவை 12 உயிரெழுத்துக்கள், 18 மெய்யெழுத்துக்கள், 216 உயிர்மெய்யெழுத்துக்கள் மற்றும் 1 ஆய்த எழுத்து ஆகும்.",
    "கணினி நினைவகம் தற்போது இயங்கும் நிரல்களுக்கான தற்காலிகத் தரவை வேகமாக வைத்திருக்கும்; சேமிப்பகம் கோப்புகளை நீண்ட காலம் பாதுகாக்கும்.",
    "சூரிய ஒளி ஆற்றல் புதுப்பிக்கத்தக்கது மற்றும் சுற்றுச்சூழல் மாசுபாட்டைக் குறைக்கும்.",
)

DIAGNOSTIC_TANGLISH_PROBES: tuple[str, ...] = (
    "Vanakkam! Naan nalla irukken, innikku Python apparam SQL database pathi kathukkalam.",
    "RAM temporarily running programs data-va fast-aa vachukkum, SSD permanent storage-aa save pannum.",
    "Sentence apparam paragraph words-ai correct connectors use panni clear-aa build pannalam.",
)


def _ordinary_token_ids(tokenizer: Any, text: str) -> list[int]:
    """Encode text without BOS/EOS and filter any remaining special tokens."""
    if hasattr(tokenizer, "special_tokens") and isinstance(tokenizer.special_tokens, dict):
        special_ids = set(tokenizer.special_tokens.values())
    else:
        vocab = getattr(tokenizer, "vocab", {})
        special_ids = {
            vocab[k]
            for k in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", "<USER>", "<ASSISTANT>", "<SYSTEM>", "\n")
            if k in vocab
        }
    ids = tokenizer.encode(text, add_bos=False, add_eos=False)
    unk_id = getattr(tokenizer, "vocab", {}).get("<UNK>")
    # Preserve <UNK> inside unk counting while counting ordinary tokens cleanly;
    # special control tokens (<PAD>/<BOS>/<EOS>/chat tags) are excluded.
    control_ids = special_ids - ({unk_id} if unk_id is not None else set())
    return [int(tid) for tid in ids if int(tid) not in control_ids]


def measure_subset_metrics(
    tokenizer: Any,
    texts: Iterable[str],
    *,
    subset_name: str,
    measure_fertility: bool = False,
) -> dict[str, Any]:
    """Measure tokenization efficiency, UNK rate, and roundtrip fidelity on a text subset."""
    records = [str(t) for t in texts if isinstance(t, str) and t.strip()]
    if not records:
        return {
            "subset": subset_name,
            "record_count": 0,
            "status": "MISSING_SUBSET",
            "utf8_bytes": 0,
            "ordinary_tokens": 0,
            "prose_words": None,
            "fertility": None,
            "bytes_per_token": None,
            "unk_tokens": 0,
            "unk_rate": None,
            "roundtrip_exact_rate": None,
        }

    unk_id = getattr(tokenizer, "vocab", {}).get("<UNK>")
    total_bytes = 0
    total_tokens = 0
    total_unks = 0
    total_words = 0
    exact_roundtrips = 0

    for text in records:
        raw_bytes = len(text.encode("utf-8", errors="strict"))
        tids = _ordinary_token_ids(tokenizer, text)
        total_bytes += raw_bytes
        total_tokens += len(tids)
        if unk_id is not None:
            total_unks += sum(1 for tid in tids if tid == unk_id)
        if measure_fertility:
            total_words += max(0, count_prose_words(text))
        decoded = tokenizer.decode(tids, skip_special_tokens=True)
        if decoded == text:
            exact_roundtrips += 1

    bytes_per_token = round(total_bytes / total_tokens, 4) if total_tokens > 0 else None
    fertility = (
        round(total_tokens / total_words, 4)
        if (measure_fertility and total_words > 0)
        else None
    )
    return {
        "subset": subset_name,
        "record_count": len(records),
        "status": "MEASURED",
        "utf8_bytes": total_bytes,
        "ordinary_tokens": total_tokens,
        "prose_words": total_words if measure_fertility else None,
        "fertility": fertility,
        "bytes_per_token": bytes_per_token,
        "unk_tokens": total_unks,
        "unk_rate": round(total_unks / total_tokens, 4) if total_tokens > 0 else 0.0,
        "roundtrip_exact_rate": round(exact_roundtrips / len(records), 4),
    }


def evaluate_against_thresholds(metrics_by_gate: dict[str, Optional[float]]) -> dict[str, Any]:
    """Compare measured metrics against frozen P1 thresholds + lossless UNK guard (fail-closed)."""
    gate_results: dict[str, dict[str, Any]] = {}
    all_passed = True

    for metric_name, (op, limit) in P1_THRESHOLDS.items():
        val = metrics_by_gate.get(metric_name)
        if val is None:
            status = "MISSING_OR_INVALID"
            all_passed = False
        elif op == "<=":
            status = "PASS" if float(val) <= limit else "FAIL"
            if status != "PASS":
                all_passed = False
        else:
            status = "PASS" if float(val) >= limit else "FAIL"
            if status != "PASS":
                all_passed = False

        gate_results[metric_name] = {
            "measured": val,
            "operator": op,
            "threshold": limit,
            "status": status,
        }

    if "overall_unk_rate" in metrics_by_gate:
        unk_val = metrics_by_gate.get("overall_unk_rate")
        if unk_val is None:
            unk_status = "MISSING_OR_INVALID"
            all_passed = False
        elif float(unk_val) == 0.0:
            unk_status = "PASS"
        else:
            unk_status = "FAIL"
            all_passed = False
        gate_results["overall_unk_rate"] = {
            "measured": unk_val,
            "operator": "==",
            "threshold": 0.0,
            "status": unk_status,
        }

    return {
        "overall_status": "PASS" if all_passed else "FAIL_OR_INCOMPLETE",
        "gates": gate_results,
    }


def evaluate_tokenizer_on_p3_splits(
    tokenizer: Any,
    *,
    tokenizer_id: str,
    p3_test_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Evaluate a tokenizer against materialized P3 test.jsonl subsets using frozen P1 gates."""
    target_path = p3_test_path or (
        Path(__file__).resolve().parent.parent / "p3_corpus" / "splits" / "test.jsonl"
    )
    if not target_path.is_file():
        return {
            "tokenizer_id": tokenizer_id,
            "p3_test_path": str(target_path),
            "status": "MISSING_P3_SPLITS",
            "threshold_evaluation": evaluate_against_thresholds(
                {
                    "tamil_fertility": None,
                    "tanglish_fertility": None,
                    "code_bytes_per_token": None,
                    "overall_bytes_per_token": None,
                    "overall_unk_rate": None,
                }
            ),
        }

    tamil_texts: list[str] = []
    tanglish_texts: list[str] = []
    code_texts: list[str] = []
    overall_texts: list[str] = []
    for raw in target_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        rec = json.loads(raw)
        txt = str(rec.get("text", ""))
        if not txt.strip():
            continue
        overall_texts.append(txt)
        subcat = str(rec.get("subcategory", ""))
        if rec.get("domain") == "code":
            code_texts.append(txt)
        elif subcat == "tamil":
            tamil_texts.append(txt)
        elif subcat == "tanglish":
            tanglish_texts.append(txt)

    m_ta = measure_subset_metrics(tokenizer, tamil_texts, subset_name="p3_test_tamil", measure_fertility=True)
    m_tg = measure_subset_metrics(tokenizer, tanglish_texts, subset_name="p3_test_tanglish", measure_fertility=True)
    m_code = measure_subset_metrics(tokenizer, code_texts, subset_name="p3_test_code", measure_fertility=False)
    m_all = measure_subset_metrics(tokenizer, overall_texts, subset_name="p3_test_overall", measure_fertility=False)

    gates = evaluate_against_thresholds(
        {
            "tamil_fertility": m_ta["fertility"],
            "tanglish_fertility": m_tg["fertility"],
            "code_bytes_per_token": m_code["bytes_per_token"],
            "overall_bytes_per_token": m_all["bytes_per_token"],
            "overall_unk_rate": m_all["unk_rate"],
        }
    )
    return {
        "tokenizer_id": tokenizer_id,
        "p3_test_path": str(target_path),
        "status": "EVALUATED",
        "record_count": len(overall_texts),
        "subsets": {
            "tamil": m_ta,
            "tanglish": m_tg,
            "code": m_code,
            "overall": m_all,
        },
        "threshold_evaluation": gates,
    }


def compare_existing_tokenizers_baseline(
    *,
    repo_root: Path = REPO_ROOT,
    baseline_path: Path = BASELINE_VALIDATED_PATH,
) -> dict[str, Any]:
    """Read-only benchmark of existing StarV tokenizers on the immutable 960 baseline + probes."""
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from ai_core.llm_tokenizer import StarVByteBPETokenizer
    from ai_core.word_id_tokenizer import StarVWordIDTokenizer

    english_texts: list[str] = []
    code_texts: list[str] = []
    if baseline_path.is_file():
        with baseline_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                txt = str(rec.get("text", ""))
                cat = str(rec.get("category", ""))
                if cat.startswith("code"):
                    code_texts.append(txt)
                else:
                    english_texts.append(txt)

    overall_baseline = english_texts + code_texts
    specs: list[tuple[str, str, Path, type]] = [
        ("v1_byte_bpe_1024", "Byte-BPE", repo_root / "ai_core" / "starv_llm_v1_tokenizer.json", StarVByteBPETokenizer),
        ("v2_byte_bpe_4096", "Byte-BPE", repo_root / "ai_core" / "starv_llm_v2_tokenizer.json", StarVByteBPETokenizer),
        ("brain_wordid_52k", "Word-ID", repo_root / "ai_core" / "starv_brain_52k_tokenizer.json", StarVWordIDTokenizer),
        ("silver_v3_wordid_100k", "Word-ID", repo_root / "ai_core" / "starv_silver_v3_tokenizer.json", StarVWordIDTokenizer),
        ("silver_v4_wordid_150k", "Word-ID", repo_root / "ai_core" / "starv_silver_v4_tokenizer.json", StarVWordIDTokenizer),
        ("silver_v4_1_wordid_250k", "Word-ID", repo_root / "ai_core" / "starv_silver_v4_1_tokenizer.json", StarVWordIDTokenizer),
    ]

    results: list[dict[str, Any]] = []
    for name, kind, tok_path, tok_cls in specs:
        if not tok_path.is_file():
            continue
        tok = tok_cls.load(tok_path)
        vocab_size = len(getattr(tok, "vocab", {}))
        m_en = measure_subset_metrics(tok, english_texts, subset_name="baseline_english_400", measure_fertility=True)
        m_code = measure_subset_metrics(tok, code_texts, subset_name="baseline_code_560", measure_fertility=False)
        m_all = measure_subset_metrics(tok, overall_baseline, subset_name="baseline_overall_960", measure_fertility=False)
        m_ta_diag = measure_subset_metrics(tok, DIAGNOSTIC_TAMIL_PROBES, subset_name="diagnostic_tamil_probe", measure_fertility=True)
        m_tg_diag = measure_subset_metrics(tok, DIAGNOSTIC_TANGLISH_PROBES, subset_name="diagnostic_tanglish_probe", measure_fertility=True)

        thresholds = evaluate_against_thresholds(
            {
                "tamil_fertility": m_ta_diag["fertility"],
                "tanglish_fertility": m_tg_diag["fertility"],
                "code_bytes_per_token": m_code["bytes_per_token"],
                "overall_bytes_per_token": m_all["bytes_per_token"],
                "overall_unk_rate": m_all["unk_rate"],
            }
        )
        results.append(
            {
                "tokenizer_id": name,
                "family": kind,
                "path": str(tok_path.relative_to(repo_root)),
                "vocab_size": vocab_size,
                "embedding_params_at_d96": vocab_size * 96,
                "embedding_params_at_d512": vocab_size * 512,
                "baseline_english_400": m_en,
                "baseline_code_560": m_code,
                "baseline_overall_960": m_all,
                "diagnostic_tamil_probe": m_ta_diag,
                "diagnostic_tanglish_probe": m_tg_diag,
                "diagnostic_p1_gate_check": thresholds,
            }
        )

    return {
        "report_type": "phase_b_existing_tokenizer_baseline_audit",
        "mode": "READ_ONLY",
        "baseline_corpus_path": str(baseline_path.relative_to(repo_root)),
        "baseline_counts": {
            "english": len(english_texts),
            "code": len(code_texts),
            "total": len(overall_baseline),
        },
        "note": (
            "English and Code metrics use the immutable 960 baseline. Tamil and Tanglish "
            "metrics are clearly isolated DIAGNOSTIC probes because P2 prose corpora currently "
            "hold 0 records. This audit does not authorize P4 tokenizer training."
        ),
        "tokenizers": results,
    }


def main() -> None:
    report = compare_existing_tokenizers_baseline()
    out_path = Path(__file__).resolve().parent.parent / "reports" / "phase_b_tokenizer_baseline_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote Phase B tokenizer baseline audit -> {out_path}")


if __name__ == "__main__":
    main()
