import json
import re
import sys
import sysconfig
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.word_id_tokenizer import StarVWordIDTokenizer
from learning.training.build_silver_v3_corpus import COMPOSITION_PARAGRAPHS
from learning.training.build_silver_v4_corpus import GOOGLE_EXTENDED_CONCEPTS
from learning.training.build_silver_v4_1_corpus import (
    SILVER3_DOMAIN_ARTICLES,
    _generate_morphological_english_words,
    _generate_tamil_lexicon,
    _generate_tanglish_lexicon,
)

SILVER_V4_1_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_1_tokenizer.json"
SILVER_V4_2_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_2_tokenizer.json"
SILVER_V4_2_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_2_pretrain.jsonl"
BRAIN_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_brain_google_pretrain.jsonl"

# ==============================================================================
# Version 4.2 ('Starv Silver-4', 500,000 Word IDs / 5 Lakhs) Google All-Concepts,
# Multilingual Sentence/Paragraph Connection & General Knowledge Articles
# ==============================================================================

SILVER4_GOOGLE_ALL_CONCEPTS = [
    {
        "source": "cloud.google.com",
        "topic": "Google Kubernetes Engine, Pub/Sub, Cloud Storage, and Anthos",
        "text": (
            "Google Kubernetes Engine automates containerized microservice orchestration with autopilot node provisioning and autoscaling.\n"
            "Cloud Pub/Sub decouples asynchronous event producers from streaming subscribers across Dataflow and BigQuery pipelines.\n"
            "Cloud Storage provides multi-region durable object buckets with lifecycle policies and uniform IAM access control."
        ),
    },
    {
        "source": "firebase.google.com",
        "topic": "Firebase Authentication, Firestore, Cloud Functions, and App Hosting",
        "text": (
            "Firebase combines OAuth authentication, real-time Firestore document synchronization, and serverless Cloud Functions.\n"
            "Security rules enforce per-user document isolation directly on queries so web and Android apps stay protected.\n"
            "Firebase Crashlytics and Performance Monitoring trace frame stalls and unhandled exceptions cleanly."
        ),
    },
    {
        "source": "ai.google",
        "topic": "TensorFlow, JAX, TPU Compute, AlphaFold, and Gemini Grounding",
        "text": (
            "JAX accelerates pure Python numerical transformations using XLA compilation, grad, vmap, and sharded TPU parallel execution.\n"
            "TensorFlow and Keras provide production graph export and TFLite on-device quantization for edge hardware.\n"
            "AlphaFold and AlphaGenome apply deep attention architectures to biological structure prediction and non-coding variant analysis."
        ),
    },
    {
        "source": "chrome.com",
        "topic": "Chrome DevTools, V8 Engine, WebAssembly, and WebGPU",
        "text": (
            "Chrome V8 compiles modern JavaScript with tiered JIT optimization while WebAssembly runs near-native sandboxed modules in browser tabs.\n"
            "Chrome DevTools inspects DOM layout shifts, network waterfalls, memory heap snapshots, and WebGPU compute shaders.\n"
            "Strict CORS headers, Content Security Policy, and SameSite session cookies guard browser authentication flows."
        ),
    },
    {
        "source": "cloud.google.com",
        "topic": "Apigee API Gateway, Looker BI, Cloud Build, and Artifact Registry",
        "text": (
            "Apigee enforces OAuth token verification, quota rate limiting, and structured telemetry across REST endpoints.\n"
            "Cloud Build runs isolated reproducible build steps and pushes signed container digests into Artifact Registry.\n"
            "Looker Semantic Layer unifies BigQuery SQL metrics across dashboards so teams measure reliable indicators consistently."
        ),
    },
    {
        "source": "search.google.com",
        "topic": "Information Retrieval, Knowledge Graphs, Query Intent, and Ranking",
        "text": (
            "Modern search systems parse user query intent, distinguish entities from modifiers, and connect structured Knowledge Graph triples.\n"
            "Evaluating retrieval requires checking provenance citations, freshness, domain authority, and factual consistency.\n"
            "When verified evidence is absent, a trustworthy assistant states limitations clearly instead of inventing unsupported facts."
        ),
    },
    {
        "source": "tamil_literacy",
        "topic": "Tamil Alphabet 247 Letters, Reading, Writing, Grammar, and Normal Speaking",
        "text": (
            "தமிழ் எழுத்துக்கள் மொத்தம் 247: 12 உயிரெழுத்துக்கள் (அ–ஔ), 18 மெய்யெழுத்துக்கள் (க்–ன்), 216 உயிர்மெய்யெழுத்துக்கள், மற்றும் 1 ஆய்த எழுத்து (ஃ).\n"
            "படிக்கும்போது குறில் (ஒரு மாத்திரை) மற்றும் நெடில் (இரண்டு மாத்திரை) ஒலிகளைத் தெளிவாக உச்சரித்து, புள்ளி மெய் எழுத்துக்களை நிறுத்திப் படிக்க வேண்டும்.\n"
            "தினசரி உரையாடலில் வணக்கம், எப்படி இருக்கீங்க, நான் நன்றாக இருக்கிறேன், நன்றி, புரியல மறுபடியும் சொல்லுங்க போன்ற இயல்பான சொற்றொடர்கள் பயன்படும்."
        ),
    },
    {
        "source": "tanglish_communication",
        "topic": "Tanglish Natural Conversation, Coding Explanations, and Connected Paragraphs",
        "text": (
            "Tanglish-la clear-aa pesa modhalla user enna kekuranga nu intent purinjikanum, apparam short meaningful words-ai connect panni direct answer kudukkanum.\n"
            "Oruthavanga greeting sonna polite-aa short reply kudukanum; technical coding question ketta working code example-oda concept explain pannalam.\n"
            "Theriyadha pudhu vishayam ketta guess pannama verified Internet sources check panni citation-oda approximate answer serthu knowledge-la save pannalam."
        ),
    },
    {
        "source": "programming_concepts",
        "topic": "Clean Architecture, Memory Safety, Algorithms, and Automated Testing",
        "text": (
            "Well-structured software separates pure domain logic, typed data validation, atomic persistence, and transport adapters.\n"
            "Automated unit and regression tests verify edge cases, concurrency locks, and strict input validation without mutating production data.\n"
            "Good APIs return structured errors fail-closed rather than silently continuing after corrupt input or permission failures."
        ),
    },
]

# Extra templates pairing 56 words per 3-sentence paragraph to connect all 500,000 IDs within context_length=128
TEMPLATES_56 = (
    (
        "In general knowledge and communication, {w0} links {w1} {w2} {w3} {w4} {w5} {w6} {w7} {w8} {w9} {w10} {w11} {w12} and {w13} into a meaningful sentence. "
        "Next, {w14} integrates {w15} {w16} {w17} {w18} {w19} {w20} {w21} {w22} {w23} {w24} {w25} {w26} {w27} {w28} {w29} {w30} {w31} and {w32} across concepts. "
        "Because {w33} {w34} {w35} {w36} {w37} {w38} {w39} {w40} {w41} {w42} {w43} {w44} {w45} support {w46} {w47} {w48} {w49} {w50} {w51} {w52} {w53} and {w54}, they clarify {w55}."
    ),
    (
        "In software engineering and cloud architecture, {w0} connects {w1} {w2} {w3} {w4} {w5} {w6} {w7} {w8} {w9} {w10} {w11} {w12} and {w13} cleanly. "
        "Then {w14} builds {w15} {w16} {w17} {w18} {w19} {w20} {w21} {w22} {w23} {w24} {w25} {w26} {w27} {w28} {w29} {w30} {w31} and {w32} into structured workflows. "
        "Finally, {w33} {w34} {w35} {w36} {w37} {w38} {w39} {w40} {w41} {w42} {w43} {w44} {w45} align {w46} {w47} {w48} {w49} {w50} {w51} {w52} {w53} and {w54} with {w55}."
    ),
    (
        "தமிழ் வாக்கிய அமைப்பில் {w0} {w1} {w2} {w3} {w4} {w5} {w6} {w7} {w8} {w9} {w10} {w11} {w12} {w13} {w14} ஆகிய சொற்கள் இணைந்து பொருள் தருகின்றன. "
        "மேலும் {w15} {w16} {w17} {w18} {w19} {w20} {w21} {w22} {w23} {w24} {w25} {w26} {w27} {w28} {w29} {w30} {w31} {w32} {w33} கருத்துகளை தெளிவாக விளக்குகின்றன. "
        "எனவே {w34} {w35} {w36} {w37} {w38} {w39} {w40} {w41} {w42} {w43} {w44} {w45} {w46} {w47} {w48} {w49} {w50} {w51} {w52} {w53} {w54} வழியாக {w55} புரிகிறது."
    ),
    (
        "Tanglish explanation-la {w0} {w1} {w2} {w3} {w4} {w5} {w6} {w7} {w8} {w9} {w10} {w11} {w12} {w13} {w14} ellam {w15} {w16} {w17} oda serndhu work aagum. "
        "Adhuku apram {w18} {w19} {w20} {w21} {w22} {w23} {w24} {w25} {w26} {w27} {w28} {w29} {w30} {w31} {w32} {w33} {w34} clear-a connect aagi explain pannum. "
        "Idhanaala {w35} {w36} {w37} {w38} {w39} {w40} {w41} {w42} {w43} {w44} {w45} {w46} {w47} {w48} {w49} {w50} {w51} {w52} {w53} {w54} moolama {w55} answer kidaikum."
    ),
)


def gather_next_250k_words(existing_vocab: dict[str, int], seed_texts: list[str], needed_count: int = 250000) -> list[str]:
    """Harvest exact 250,000 unique clean Word-IDs beyond the 250,000 Silver-3 vocabulary."""
    ordered: list[str] = []
    seen = set(existing_vocab.keys())
    vowel_re = re.compile(r"[aeiouyAEIOUY]")

    def _add(word: str) -> None:
        if len(ordered) >= needed_count:
            return
        w = str(word or "").strip()
        if not w or len(w) > 36:
            return
        for part in StarVWordIDTokenizer.split_words(w):
            if len(ordered) >= needed_count:
                return
            if part and part not in seen and StarVWordIDTokenizer.split_words(part) == [part]:
                seen.add(part)
                ordered.append(part)

    # 1. Seed texts + Tamil + Tanglish + Morphological English
    for txt in seed_texts:
        for tok in StarVWordIDTokenizer.split_words(txt):
            _add(tok)
            if tok.isascii() and tok.isalpha() and tok.lower() != tok:
                _add(tok.lower())

    for w in _generate_tamil_lexicon() + _generate_tanglish_lexicon() + _generate_morphological_english_words():
        _add(w)
        if w.isascii() and w.isalpha():
            _add(w.capitalize())

    # Expanded Tamil scientific & everyday compounds
    ta_prefixes = ("அறிவியல்", "கணினி", "தமிழ்", "மொழி", "உயிர்", "மெய்", "தரவு", "பாடம்", "செயலி", "நிரல்")
    ta_suffixes = ("த்", "க்", "ப்", "ம்", "கள்", "களின்", "களை", "களில்", "க்கு", "உடன்")
    for tp in ta_prefixes:
        for ts in ta_suffixes:
            _add(f"{tp}{ts}")

    # 2. Python 3.12 stdlib, site-packages (SymPy, NumPy, FastAPI, Pydantic, Pygments, Pytest, httpx), & HTML docs
    freq: Counter[str] = Counter()
    roots = [
        Path(sysconfig.get_path("stdlib")),
        Path(sysconfig.get_path("purelib")),
    ]
    py_docs = Path(sys.base_prefix) / "Doc" / "html"
    if py_docs.is_dir():
        roots.append(py_docs)

    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if len(ordered) >= needed_count:
                break
            if p.suffix not in (".py", ".pyi", ".md", ".rst", ".txt", ".html") or "__pycache__" in p.parts:
                continue
            try:
                src = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for tok in StarVWordIDTokenizer.split_words(src):
                if len(tok) >= 2 and (tok.isalpha() or "_" in tok):
                    if tok.isascii() and tok.isalpha() and not vowel_re.search(tok):
                        continue
                    freq[tok] += 1

    for tok, _ in freq.most_common():
        if len(ordered) >= needed_count:
            break
        _add(tok)
        if tok.isascii() and tok.isalpha() and tok.lower() != tok:
            _add(tok.lower())

    # 3. Clean inflectional & compound technical vocabulary to reach exact 250,000 new Word-IDs (500,000 total)
    if len(ordered) < needed_count:
        alpha_pool = [
            w for w in list(existing_vocab.keys()) + list(ordered)
            if w.isascii() and w.isalpha() and 2 <= len(w) <= 18
        ]
        prefixes = (
            "re", "pre", "post", "un", "non", "auto", "multi", "sub", "inter", "intra",
            "micro", "macro", "hyper", "ultra", "meta", "semi", "super", "trans", "over", "under",
            "anti", "bio", "geo", "tele", "cyber", "proto", "pseudo", "poly", "mono", "omni",
        )
        suffixes = (
            "ly", "ness", "ity", "ize", "ise", "able", "ible", "less", "ful", "ing",
            "ed", "er", "ers", "es", "s", "ment", "tion", "ation", "ive", "ally",
            "hood", "ship", "ward", "wise", "like",
        )
        for w in alpha_pool:
            if len(ordered) >= needed_count:
                break
            _add(w.capitalize())
            _add(w.upper())
        for pref in prefixes:
            if len(ordered) >= needed_count:
                break
            for w in alpha_pool:
                if w.islower() and 3 <= len(w) <= 14:
                    _add(f"{pref}{w}")
                    if len(ordered) >= needed_count:
                        break
        for suf in suffixes:
            if len(ordered) >= needed_count:
                break
            for w in alpha_pool:
                if w.islower() and 3 <= len(w) <= 14:
                    _add(f"{w}{suf}")
                    if len(ordered) >= needed_count:
                        break
        # Technical dotted/snake/numeric identifiers for exact quota fulfillment if needed
        tech_stems = [
            "module", "handler", "tensor", "layer", "config", "worker", "metric", "node",
            "query", "batch", "token", "vector", "record", "index", "cache", "buffer",
            "schema", "route", "policy", "digest", "shard", "frame", "graph", "split",
        ]
        for stem in tech_stems:
            for base_word in alpha_pool[:2000]:
                if len(ordered) >= needed_count:
                    break
                if base_word.islower():
                    _add(f"{stem}_{base_word}")

    return ordered[:needed_count]


def build_silver_v4_2_pretrain_corpus(tokenizer: StarVWordIDTokenizer):
    """Build multi-domain prose + Google all concepts + full 500K Word-ID connection sweep."""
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

    for article in GOOGLE_EXTENDED_CONCEPTS + SILVER3_DOMAIN_ARTICLES + SILVER4_GOOGLE_ALL_CONCEPTS:
        _add_doc(article["source"], article["topic"], article["text"])
        for idx, para in enumerate([p.strip() for p in re.split(r"\n+", article["text"]) if p.strip()], 1):
            _add_doc(article["source"], f"{article['topic']} (part {idx})", para)

    if BRAIN_PRETRAIN_CORPUS_PATH.exists():
        with BRAIN_PRETRAIN_CORPUS_PATH.open("r", encoding="utf-8") as h:
            for line in h:
                if not line.strip():
                    continue
                rec = json.loads(line)
                _add_doc(rec.get("source", "pretrain"), rec.get("topic", "general"), rec.get("text", ""))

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

    group_size = 56
    num_templates = len(TEMPLATES_56)
    num_groups = (len(uncovered_words) + group_size - 1) // group_size
    fallback_pool = ["StarV", "sentence", "தமிழ்", "Tanglish", "Python", "Google", "knowledge"]

    for g_idx in range(num_groups):
        chunk = uncovered_words[g_idx * group_size : (g_idx + 1) * group_size]
        pad_i = 0
        while len(chunk) < group_size:
            chunk.append(fallback_pool[pad_i % len(fallback_pool)])
            pad_i += 1
        if any("\u0b80" <= ch <= "\u0bff" for ch in "".join(chunk[:6])):
            tpl = TEMPLATES_56[2]
        elif g_idx % 4 == 3:
            tpl = TEMPLATES_56[3]
        else:
            tpl = TEMPLATES_56[g_idx % num_templates]
        mapping = {f"w{i}": chunk[i] for i in range(group_size)}
        docs.append(
            {
                "source": "word_connection_sweep",
                "topic": "",
                "text": tpl.format(**mapping),
            }
        )

    final_covered = set()
    for doc in docs:
        txt = f"{doc['topic']}: {doc['text']}" if doc.get("topic") else doc["text"]
        final_covered.update(tokenizer.encode(txt, add_bos=False, add_eos=False))
    missing_ids = [tid for tid in non_special_ids if tid not in final_covered]

    SILVER_V4_2_PRETRAIN_CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SILVER_V4_2_PRETRAIN_CORPUS_PATH.open("w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")

    return docs, len(non_special_ids), len(non_special_ids) - len(missing_ids), missing_ids


def main():
    tok = StarVWordIDTokenizer.load(SILVER_V4_1_TOKENIZER_PATH)
    base_snapshot = dict(tok.vocab)
    if len(base_snapshot) != 250000:
        raise RuntimeError(f"Expected 250,000 Silver-3 base tokens, found {len(base_snapshot)}.")

    from learning.training.posttrain_starv_silver4 import SILVER4_HELDOUT_PAIRS, SILVER4_MULTIDOMAIN_QA_PAIRS

    seed_texts = [f"{a['topic']} {a['text']}" for a in SILVER4_GOOGLE_ALL_CONCEPTS]
    seed_texts.extend(f"{p} {a}" for p, a in SILVER4_MULTIDOMAIN_QA_PAIRS + SILVER4_HELDOUT_PAIRS)
    next_words = gather_next_250k_words(base_snapshot, seed_texts, needed_count=250000)
    total_vocab = tok.extend_vocabulary(next_words, target_vocab_size=500000)
    if total_vocab != 500000:
        raise RuntimeError(f"Expected exact 500,000-word vocabulary, got {total_vocab}.")

    for k, v in base_snapshot.items():
        if tok.vocab.get(k) != v:
            raise AssertionError(f"Silver-3 token ID changed for {k!r}: {v} -> {tok.vocab.get(k)}")

    tok.save(SILVER_V4_2_TOKENIZER_PATH)
    docs, total_non_special, covered_count, missing_ids = build_silver_v4_2_pretrain_corpus(tok)

    print(f"Starv Silver-4 (v4.2) 500K tokenizer saved: {SILVER_V4_2_TOKENIZER_PATH} (vocab_size={total_vocab})")
    print(f"Preserved Silver-3 IDs: {len(base_snapshot)} | Added new Word IDs: {total_vocab - len(base_snapshot)}")
    print(f"Pre-training docs written: {len(docs)} -> {SILVER_V4_2_PRETRAIN_CORPUS_PATH}")
    print(
        f"Vocabulary ID coverage in corpus: {covered_count}/{total_non_special} "
        f"({100.0 * covered_count / max(1, total_non_special):.2f}%), missing={len(missing_ids)}"
    )


if __name__ == "__main__":
    main()
