import json
import re
import sys
import sysconfig
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.word_id_tokenizer import SPECIAL_TOKENS, StarVWordIDTokenizer

BRAIN_52K_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_brain_52k_tokenizer.json"
SILVER_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v3_tokenizer.json"
SILVER_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v3_pretrain.jsonl"
BRAIN_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_brain_google_pretrain.jsonl"

# Curated cross-domain vocabulary & prose seeds ensuring all domains (everyday conversation,
# science, health, history, finance, cooking, computing, AI, workplace) connect smoothly.
EXTRA_DOMAIN_PROSE_WORDS = [
    "Silver", "silver", "paragraph", "paragraphs", "sentence", "sentences",
    "grammar", "meaning", "connect", "connecting", "connection", "clauses",
    "punctuation", "question", "understanding", "explanation", "everyday",
    "breakfast", "lunch", "dinner", "groceries", "recipe", "kitchen", "vegetable",
    "vegetables", "protein", "fiber", "hydration", "exercise", "stretching",
    "budget", "savings", "expense", "expenses", "invoice", "receipt", "salary",
    "climate", "weather", "forecast", "temperature", "rainfall", "sunlight",
    "history", "geography", "culture", "language", "literature", "music",
    "hospital", "doctor", "medicine", "appointment", "symptom", "recovery",
    "classroom", "homework", "notebook", "curriculum", "library", "research",
    "teamwork", "deadline", "schedule", "calendar", "priority", "milestone",
    "database", "architecture", "algorithm", "encryption", "latency", "throughput",
    "reliability", "scalability", "observability", "deployment", "rollback",
    "verification", "testing", "debugging", "refactoring", "documentation",
]

# Diverse grammatical sentence & mini-paragraph frames that connect multiple target
# vocabulary words together while teaching real clause transitions and sentence boundaries.
CONNECTION_SENTENCE_TEMPLATES = (
    (
        "{w0} links with {w1} and {w2}, while {w3} supports {w4} and {w5} in {w6}. "
        "Because {w7} guides {w8}, connecting {w9}, {w10}, and {w11} clarifies {w12}, {w13}, {w14}, {w15}, {w16}, and {w17}."
    ),
    (
        "Good paragraphs relate {w0} to {w1} before joining {w2}, {w3}, and {w4}. "
        "Although {w5} contrasts with {w6}, {w7} bridges {w8} and {w9} toward {w10}, {w11}, {w12}, {w13}, {w14}, {w15}, {w16}, and {w17}."
    ),
    (
        "In conversation, pairing {w0} with {w1} explains {w2}, {w3}, and {w4}; "
        "therefore {w5}, {w6}, {w7}, and {w8} combine with {w9}, {w10}, {w11}, {w12}, {w13}, {w14}, {w15}, {w16}, and {w17}."
    ),
)

COMPOSITION_PARAGRAPHS = [
    (
        "sentence_connection",
        "Writing clear connected sentences starts with naming a subject, choosing an active verb, "
        "and linking related clauses with transitions such as because, while, although, therefore, "
        "and however. Each paragraph focuses on one central idea so readers follow the explanation "
        "effortlessly from opening statement to conclusion.",
    ),
    (
        "paragraph_structure",
        "A well-structured paragraph opens with a topic sentence stating the core point, follows with "
        "two or three supporting sentences that explain mechanisms or give concrete examples, and ends "
        "with a short summary sentence connecting back to the main question.",
    ),
    (
        "question_comprehension",
        "Understanding a user question accurately requires identifying what the user is asking for: "
        "a simple definition, a step-by-step how-to answer, a comparison between two options, a fix "
        "for a problem, or a friendly everyday conversation reply matched to prior turns.",
    ),
    (
        "cross_domain_synthesis",
        "Across computing, science, health, finance, education, and daily productivity, words earn "
        "their exact meaning from context. Connecting technical terms cleanly with plain everyday "
        "language makes answers both accurate and easy to understand.",
    ),
]


def gather_next_48k_words(existing_vocab: dict, needed_count: int = 48000):
    """Collect >= 48,000 clean new words disjoint from the existing 52,000 IDs."""
    clean_re = re.compile(r"^[a-z]{2,22}$")
    vowel_re = re.compile(r"[aeiouy]")
    alpha_re = re.compile(r"[A-Za-z]+")
    doc_re = re.compile(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|#[^\n]*')

    freq = Counter()
    for root in (
        Path(sysconfig.get_path("stdlib")),
        Path(sysconfig.get_path("purelib")),
    ):
        if not root.exists():
            continue
        for py_path in root.rglob("*.py"):
            if "__pycache__" in py_path.parts:
                continue
            try:
                src = py_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for blk in doc_re.findall(src):
                for w in alpha_re.findall(blk):
                    lw = w.lower()
                    if clean_re.match(lw) and vowel_re.search(lw):
                        freq[lw] += 1
        for ext in ("*.pyi", "*.md", "*.rst", "*.txt"):
            for txt_path in root.rglob(ext):
                try:
                    src = txt_path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for w in alpha_re.findall(src):
                    lw = w.lower()
                    if clean_re.match(lw) and vowel_re.search(lw):
                        freq[lw] += 1

    ordered = []
    seen = set(existing_vocab.keys())

    def _add(w):
        if w and w not in seen:
            seen.add(w)
            ordered.append(w)

    for w in EXTRA_DOMAIN_PROSE_WORDS:
        _add(w)

    new_lower = [w for w, _ in freq.most_common() if w not in seen]
    for w in new_lower:
        _add(w)

    exist_lower = sorted(
        w for w in existing_vocab
        if w.isalpha() and w.islower() and len(w) >= 2
    )
    for w in exist_lower + new_lower:
        if len(ordered) >= needed_count + 1000:
            break
        _add(w.capitalize())

    return ordered[:needed_count]


def build_silver_pretrain_corpus(tokenizer: StarVWordIDTokenizer):
    """
    Build Stage 1 pre-training corpus combining natural Google + StarV multi-domain prose
    with grammatical word-connection paragraphs covering 100% of all 100,000 word IDs.
    """
    docs = []
    seen_texts = set()

    def _add_doc(source, topic, text):
        cleaned = " ".join(str(text).split())
        if len(cleaned) < 12 or cleaned in seen_texts:
            return
        seen_texts.add(cleaned)
        docs.append({"source": source, "topic": topic, "text": cleaned})

    # 1. Include sentence/paragraph composition guides (repeated modestly so structure anchors cleanly)
    for topic, text in COMPOSITION_PARAGRAPHS:
        _add_doc("composition_guide", topic, text)

    # 2. Reuse curated Google public-doc & StarV prose from Brain 52K pretrain corpus
    if BRAIN_PRETRAIN_CORPUS_PATH.exists():
        with BRAIN_PRETRAIN_CORPUS_PATH.open("r", encoding="utf-8") as h:
            for line in h:
                if not line.strip():
                    continue
                rec = json.loads(line)
                _add_doc(rec.get("source", "pretrain"), rec.get("topic", "general"), rec.get("text", ""))

    # 3. Track exact token IDs already covered by Part 1 + Part 2 natural prose
    covered_ids = set(tokenizer.special_tokens.values())
    for doc in docs:
        ids = tokenizer.encode(f"{doc['topic']}: {doc['text']}", add_bos=False, add_eos=False)
        covered_ids.update(ids)

    non_special_ids = sorted(
        tid for tok, tid in tokenizer.vocab.items()
        if tok not in tokenizer.special_tokens
    )
    uncovered_words = [
        tokenizer.reverse_vocab[tid]
        for tid in non_special_ids
        if tid not in covered_ids
    ]

    # 4. Pack all remaining uncovered word IDs into concise multi-clause grammatical
    #    sentences and mini-paragraphs so EVERY single word ID receives context gradients.
    group_size = 18
    num_templates = len(CONNECTION_SENTENCE_TEMPLATES)
    num_groups = (len(uncovered_words) + group_size - 1) // group_size
    fallback_pool = EXTRA_DOMAIN_PROSE_WORDS + ["sentence", "context", "domain", "idea", "knowledge"]

    for g_idx in range(num_groups):
        chunk = uncovered_words[g_idx * group_size : (g_idx + 1) * group_size]
        pad_i = 0
        while len(chunk) < group_size:
            chunk.append(fallback_pool[pad_i % len(fallback_pool)])
            pad_i += 1
        tpl = CONNECTION_SENTENCE_TEMPLATES[g_idx % num_templates]
        mapping = {f"w{i}": chunk[i] for i in range(group_size)}
        para = tpl.format(**mapping)
        docs.append(
            {
                "source": "word_connection_sweep",
                "topic": "",
                "text": para,
            }
        )

    # Verify 100.0% non-special vocabulary coverage across the generated pre-training corpus
    final_covered = set()
    for doc in docs:
        txt = f"{doc['topic']}: {doc['text']}" if doc.get("topic") else doc["text"]
        final_covered.update(
            tokenizer.encode(txt, add_bos=False, add_eos=False)
        )
    missing_ids = [tid for tid in non_special_ids if tid not in final_covered]

    SILVER_PRETRAIN_CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SILVER_PRETRAIN_CORPUS_PATH.open("w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")

    return docs, len(non_special_ids), len(non_special_ids) - len(missing_ids), missing_ids


def main():
    base_tok = StarVWordIDTokenizer.load(BRAIN_52K_TOKENIZER_PATH)
    base_count = len(base_tok.vocab)
    if base_count != 52000:
        raise RuntimeError(f"Expected 52,000 base tokens, found {base_count}.")

    base_snapshot = dict(base_tok.vocab)
    next_words = gather_next_48k_words(base_snapshot, needed_count=48000)
    total_vocab = base_tok.extend_vocabulary(next_words, target_vocab_size=100000)
    if total_vocab != 100000:
        raise RuntimeError(f"Expected exact 100,000-word vocabulary, got {total_vocab}.")

    # Confirm byte-for-byte identity of the first 52,000 Word IDs
    for k, v in base_snapshot.items():
        if base_tok.vocab.get(k) != v:
            raise AssertionError(f"Base token ID changed for {k!r}: {v} -> {base_tok.vocab.get(k)}")

    base_tok.save(SILVER_TOKENIZER_PATH)
    docs, total_non_special, covered_count, missing_ids = build_silver_pretrain_corpus(base_tok)

    print(f"Starv Silver 100K tokenizer saved: {SILVER_TOKENIZER_PATH} (vocab_size={total_vocab})")
    print(f"Preserved base IDs: {len(base_snapshot)} | Added new Word IDs: {total_vocab - len(base_snapshot)}")
    print(f"Pre-training docs written: {len(docs)} -> {SILVER_PRETRAIN_CORPUS_PATH}")
    print(
        f"Vocabulary ID coverage in corpus: {covered_count}/{total_non_special} "
        f"({100.0 * covered_count / max(1, total_non_special):.2f}%), missing={len(missing_ids)}"
    )


if __name__ == "__main__":
    main()
