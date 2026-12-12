"""Convert the 500K Word-ID corpus into Separate Words & Word-IDs -> Joined Sentences format.

Exports every token in `ai_core/starv_silver_v4_2_tokenizer.json` (vocab_size=500,000)
as individual separate word records (zero bundled sentences inside the token vocabulary)
and constructs structured training sequences showing how separate words and Word-IDs
join into grammatically correct English, Tamil, Tanglish, Google-ecosystem, and Code
sentences for question understanding.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.word_id_tokenizer import StarVWordIDTokenizer
from learning.training.build_silver_v3_corpus import COMPOSITION_PARAGRAPHS
from learning.training.build_silver_v4_corpus import GOOGLE_EXTENDED_CONCEPTS
from learning.training.build_silver_v4_1_corpus import SILVER3_DOMAIN_ARTICLES
from learning.training.build_silver_v4_2_corpus import SILVER4_GOOGLE_ALL_CONCEPTS
from learning.training.train_bpe_retry_loop import CORE_SCIENCE_AND_CODE_ARTICLES

SILVER4_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_2_tokenizer.json"
SEPARATE_WORDS_500K_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_2_separate_words_500k.jsonl"
WORD_JOIN_PRETRAIN_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_2_word_join_pretrain.jsonl"

# Compact 42-word separate -> joined sentence templates (< 115 tokens <= context_length=128)
JOIN_TEMPLATES_42 = (
    (
        "Words: {w0} {w1} {w2} {w3} {w4} {w5} {w6} {w7} {w8} {w9} {w10} {w11} {w12} {w13} {w14} {w15} {w16} {w17} {w18} {w19} {w20} | "
        "Joined: {w0} {w1} {w2} {w3} {w4} {w5} connect {w6} {w7} {w8} {w9} {w10} {w11} {w12} and {w13} {w14} {w15} {w16} {w17} {w18} with {w19} {w20}. "
        "Next: {w21} {w22} {w23} {w24} {w25} {w26} {w27} {w28} {w29} {w30} {w31} explain {w32} {w33} {w34} {w35} {w36} {w37} {w38} {w39} {w40} and {w41}."
    ),
    (
        "Separate: {w0} {w1} {w2} {w3} {w4} {w5} {w6} {w7} {w8} {w9} {w10} {w11} {w12} {w13} | "
        "Joined: In software, {w0} {w1} {w2} {w3} {w4} link {w5} {w6} {w7} {w8} {w9} {w10} {w11} {w12} to {w13} {w14} {w15} {w16} {w17} {w18} {w19}. "
        "Also {w20} {w21} {w22} {w23} {w24} {w25} {w26} {w27} {w28} {w29} {w30} {w31} {w32} {w33} {w34} {w35} {w36} {w37} {w38} {w39} support {w40} {w41}."
    ),
    (
        "தனிச்சொற்கள்: {w0} {w1} {w2} {w3} {w4} {w5} {w6} {w7} {w8} {w9} | "
        "வாக்கியம்: {w0} {w1} {w2} {w3} {w4} {w5} {w6} {w7} {w8} {w9} {w10} {w11} {w12} {w13} {w14} {w15} {w16} {w17} {w18} {w19} {w20} இணைந்து பொருள் தருகின்றன. "
        "மேலும் {w21} {w22} {w23} {w24} {w25} {w26} {w27} {w28} {w29} {w30} {w31} {w32} {w33} {w34} {w35} {w36} {w37} {w38} {w39} {w40} {w41} புரிகிறது."
    ),
    (
        "Words: {w0} {w1} {w2} {w3} {w4} {w5} {w6} {w7} {w8} {w9} {w10} {w11} | "
        "Joined: Tanglish-la {w0} {w1} {w2} {w3} {w4} {w5} {w6} {w7} {w8} {w9} {w10} {w11} {w12} {w13} {w14} {w15} {w16} {w17} {w18} serndhu {w19} {w20} work aagum. "
        "Adhanaala {w21} {w22} {w23} {w24} {w25} {w26} {w27} {w28} {w29} {w30} {w31} {w32} {w33} {w34} {w35} {w36} {w37} {w38} {w39} moolam {w40} {w41} answer kidaikum."
    ),
)


def _classify_token_script(token: str) -> str:
    if any("\u0b80" <= ch <= "\u0bff" for ch in token):
        return "tamil"
    if token.isascii() and token.isalpha():
        return "english_or_tanglish"
    if token.isdigit():
        return "number"
    return "symbol_or_special"


def export_separate_500k_word_ids(tokenizer: StarVWordIDTokenizer) -> dict:
    """Export all 500,000 tokens as separate individual word-ID records (no sentence blobs)."""
    SEPARATE_WORDS_500K_PATH.parent.mkdir(parents=True, exist_ok=True)
    spaces_found = 0
    total = 0

    with SEPARATE_WORDS_500K_PATH.open("w", encoding="utf-8") as handle:
        for tid in sorted(tokenizer.reverse_vocab.keys()):
            word = tokenizer.reverse_vocab[tid]
            if word not in tokenizer.special_tokens and (" " in word or "\t" in word):
                spaces_found += 1
            rec = {
                "token_id": tid,
                "word": word,
                "is_special": word in tokenizer.special_tokens,
                "script": _classify_token_script(word),
            }
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total += 1

    return {"total_word_ids": total, "tokens_with_spaces": spaces_found}


def _to_word_join_doc(tokenizer: StarVWordIDTokenizer, sentence: str, topic: str = "") -> str | None:
    words = StarVWordIDTokenizer.split_words(sentence)
    if len(words) < 4:
        return None
    sample_words = words[:14]
    ids = tokenizer.encode(" ".join(sample_words), add_bos=False, add_eos=False)
    id_str = " ".join(str(tid) for tid in ids[:12])
    word_str = " ".join(sample_words[:12])
    prefix = f"[{topic}] " if topic else ""
    joined = " ".join(sentence.split())
    return f"{prefix}IDs: {id_str} | Separate: {word_str} | Sentence: {joined}"


def build_word_join_corpus(tokenizer: StarVWordIDTokenizer) -> dict:
    """Build sentence-split separate-word -> joined-sentence training corpus for all 500K IDs."""
    docs: list[dict[str, str]] = []
    seen_texts: set[str] = set()

    def _add_doc(source: str, topic: str, text: str) -> None:
        cleaned = " ".join(str(text).split())
        if len(cleaned) < 12 or cleaned in seen_texts:
            return
        seen_texts.add(cleaned)
        docs.append({"source": source, "topic": topic, "text": cleaned})

    for topic, text in COMPOSITION_PARAGRAPHS:
        _add_doc("composition_guide", topic, text)

    all_articles = (
        CORE_SCIENCE_AND_CODE_ARTICLES
        + GOOGLE_EXTENDED_CONCEPTS
        + SILVER3_DOMAIN_ARTICLES
        + SILVER4_GOOGLE_ALL_CONCEPTS
    )
    for article in all_articles:
        _add_doc(article["source"], article["topic"], article["text"])
        # Split sentences explicitly into IDs + Separate Words -> Joined Sentence training records
        sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+|\n+", article["text"]) if s.strip()]
        for sent in sentences:
            formatted = _to_word_join_doc(tokenizer, sent, topic=article["topic"])
            if formatted:
                _add_doc("separate_to_joined", "", formatted)

    # Track covered non-special tokens so EVERY single one of the 500,000 IDs is exercised
    covered_ids = set(tokenizer.special_tokens.values())
    for doc in docs:
        txt = f"{doc['topic']}: {doc['text']}" if doc.get("topic") else doc["text"]
        covered_ids.update(tokenizer.encode(txt, add_bos=False, add_eos=False))

    non_special_ids = sorted(
        tid for tok, tid in tokenizer.vocab.items()
        if tok not in tokenizer.special_tokens
    )
    uncovered_words = [
        tokenizer.reverse_vocab[tid]
        for tid in non_special_ids
        if tid not in covered_ids
    ]

    group_size = 42
    num_groups = (len(uncovered_words) + group_size - 1) // group_size
    fallback_pool = ["StarV", "sentence", "தமிழ்", "Tanglish", "Python", "Google", "knowledge"]

    for g_idx in range(num_groups):
        chunk = uncovered_words[g_idx * group_size : (g_idx + 1) * group_size]
        pad_i = 0
        while len(chunk) < group_size:
            chunk.append(fallback_pool[pad_i % len(fallback_pool)])
            pad_i += 1
        if any("\u0b80" <= ch <= "\u0bff" for ch in "".join(chunk[:6])):
            tpl = JOIN_TEMPLATES_42[2]
        elif g_idx % 4 == 3:
            tpl = JOIN_TEMPLATES_42[3]
        else:
            tpl = JOIN_TEMPLATES_42[g_idx % len(JOIN_TEMPLATES_42)]
        mapping = {f"w{i}": chunk[i] for i in range(group_size)}
        docs.append({"source": "word_connection_sweep", "topic": "", "text": tpl.format(**mapping)})

    final_covered = set()
    for doc in docs:
        txt = f"{doc['topic']}: {doc['text']}" if doc.get("topic") else doc["text"]
        final_covered.update(tokenizer.encode(txt, add_bos=False, add_eos=False))
    missing_ids = [tid for tid in non_special_ids if tid not in final_covered]

    WORD_JOIN_PRETRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with WORD_JOIN_PRETRAIN_PATH.open("w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")

    return {
        "docs_written": len(docs),
        "non_special_total": len(non_special_ids),
        "covered": len(non_special_ids) - len(missing_ids),
        "missing": len(missing_ids),
        "sweep_groups": num_groups,
    }


def main():
    tok = StarVWordIDTokenizer.load(SILVER4_TOKENIZER_PATH)
    sep_stats = export_separate_500k_word_ids(tok)
    join_stats = build_word_join_corpus(tok)
    print(
        f"500K Separate Words Exported -> {SEPARATE_WORDS_500K_PATH} "
        f"(total={sep_stats['total_word_ids']}, tokens_with_spaces={sep_stats['tokens_with_spaces']})"
    )
    print(
        f"500K Separate->Joined Corpus Written -> {WORD_JOIN_PRETRAIN_PATH} "
        f"(docs={join_stats['docs_written']}, covered={join_stats['covered']}/{join_stats['non_special_total']}, missing={join_stats['missing']})"
    )


if __name__ == "__main__":
    main()
