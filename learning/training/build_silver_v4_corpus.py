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

SILVER_V3_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v3_tokenizer.json"
SILVER_V4_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_tokenizer.json"
SILVER_V4_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_pretrain.jsonl"
BRAIN_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_brain_google_pretrain.jsonl"

# Curated Google public-docs knowledge articles across extended official Google ecosystems
# (Firebase, Chrome DevTools/MV3, Google Search Central, TensorFlow, Flutter, Google Safety,
#  Google Cloud GKE/BigQuery/Storage/PubSub, and Google Research / DeepMind).
GOOGLE_EXTENDED_CONCEPTS = [
    {
        "source": "firebase.google.com",
        "topic": "Firebase Authentication, Cloud Firestore, Realtime Database, and Cloud Functions",
        "text": (
            "Firebase Authentication manages user sign-in across passwords, federated Google, Apple, "
            "or GitHub providers, and custom JWT tokens while supplying user UIDs to security rules.\n"
            "Cloud Firestore stores structured documents inside hierarchical collections and subcollections, "
            "delivering real-time onSnapshot listeners, offline caching, complex multi-field queries, "
            "and declarative firestore.rules authorization.\n"
            "Firebase Realtime Database organizes data as one unified JSON tree tuned for ultra-low-latency "
            "synchronization such as live chat, whereas Cloud Functions runs serverless backend JavaScript, "
            "TypeScript, or Python handlers on Auth, database, and HTTPS triggers."
        ),
    },
    {
        "source": "developer.chrome.com",
        "topic": "Chrome DevTools, Core Web Vitals, Lighthouse, and Manifest V3 Extensions",
        "text": (
            "Chrome DevTools and Lighthouse evaluate Core Web Vitals for web performance: Largest Contentful "
            "Paint measures loading speed, Interaction to Next Paint measures input responsiveness, and "
            "Cumulative Layout Shift tracks visual stability.\n"
            "Manifest V3 Chrome DevTools extensions isolate a devtools_page connected via message passing "
            "to an event-driven Extension Service Worker rather than persistent background pages. "
            "Using chrome.devtools.panels, inspectedWindow, and network APIs under strict Content Security "
            "Policy forbids remotely hosted code and improves browser security."
        ),
    },
    {
        "source": "tensorflow.org",
        "topic": "TensorFlow, Keras, TensorBoard, SavedModel, and TensorFlow Lite",
        "text": (
            "TensorFlow executes numerical tensor graphs across CPUs, GPUs, and TPUs, while tf.keras "
            "provides Sequential, Functional, and Subclassing APIs for neural networks.\n"
            "Training optimizes weights through model.fit or custom tf.GradientTape loops, monitored in "
            "TensorBoard for loss curves, execution graphs, and embedding projections.\n"
            "SavedModel serializes full graphs and signatures cleanly without requiring source code for "
            "serving, while TensorFlow Lite converts and quantizes models into compact FlatBuffer files "
            "for fast on-device mobile and embedded inference."
        ),
    },
    {
        "source": "developers.google.com/search",
        "topic": "Google Search Central Crawling, Indexing, Structured Data, and CrUX",
        "text": (
            "Google Search discovers URLs via crawling with Googlebot, guided by robots.txt rules, XML "
            "sitemaps, internal links, and smart crawl budget use. During indexing, Google renders pages, "
            "resolves duplicate URLs using canonical tags, and applies mobile-first indexing.\n"
            "Adding JSON-LD structured data verified with Rich Results Test clarifies page meaning for "
            "Search rich snippets, while Google Search Console and CrUX track real-world Core Web Vitals "
            "targeting LCP under 2.5 seconds, INP under 200 milliseconds, and CLS under 0.1."
        ),
    },
    {
        "source": "flutter.dev",
        "topic": "Flutter Widgets, StatelessWidget vs StatefulWidget, BuildContext, and State Management",
        "text": (
            "Everything in a Flutter user interface is a widget composed in a declarative widget tree. "
            "A StatelessWidget renders immutable configuration passed from parents, while a StatefulWidget "
            "pairs with a persistent State object that triggers UI updates through setState.\n"
            "BuildContext locates where a widget sits in the tree for Theme, MediaQuery, Navigator, or "
            "InheritedWidget lookups. Ephemeral local state stays inside a widget, whereas shared app state "
            "uses InheritedWidget, Provider, Riverpod, or BLoC patterns."
        ),
    },
    {
        "source": "safety.google",
        "topic": "Google Safe Browsing, Privacy Controls, Encryption, and Incognito Mode",
        "text": (
            "Google Safe Browsing warns users in real time against dangerous websites, harmful downloads, "
            "and phishing across Chrome, Search, Gmail, and Google Play Protect, with Enhanced Protection "
            "applying proactive AI threat checks.\n"
            "Privacy controls include auto-delete timers (3, 18, or 36 months) for activity history, "
            "extra 2FA checks on My Activity, and Chrome Safety Check for compromised passwords.\n"
            "HTTPS and TLS encrypt data in transit, on-device keys protect saved passwords, and Incognito "
            "mode avoids storing local browsing history and cookies on shared devices."
        ),
    },
    {
        "source": "cloud.google.com/products",
        "topic": "Google Cloud GKE, Compute Engine, Cloud Storage, BigQuery, and Pub/Sub",
        "text": (
            "Google Kubernetes Engine orchestrates containerized Pods across clusters in Autopilot managed "
            "mode or Standard node mode with secure Workload Identity IAM access. Compute Engine runs "
            "scalable VM instances with Persistent Disks and discounted Spot VMs.\n"
            "Cloud Storage organizes objects in buckets across Standard, Nearline, Coldline, and Archive "
            "storage classes with automatic lifecycle rules. BigQuery analyzes petabyte SQL tables using "
            "partitioning and clustering slots, while Pub/Sub decouples streaming producers and consumers "
            "across topics and push or pull subscriptions."
        ),
    },
    {
        "source": "research.google",
        "topic": "Google Research & DeepMind: PageRank, MapReduce, TPUs, AlphaFold, and Gemma",
        "text": (
            "Foundational Google systems began with PageRank modeling web hyperlinks as importance votes "
            "and MapReduce splitting petabyte batch computation into parallel map and reduce phases.\n"
            "Custom Tensor Processing Units (TPUs) accelerate large matrix multiplication for neural "
            "training and inference. Google DeepMind built AlphaFold with Evoformer and Invariant Point "
            "Attention to predict 3D protein structures, and released Gemma lightweight open models "
            "derived from Gemini Transformer research."
        ),
    },
]

GOOGLE_PROPER_AND_CONCEPT_SEEDS = [
    "Silver-2", "Firebase", "Firestore", "Realtime", "JWT", "JWTs", "onSnapshot", "NoSQL",
    "firestore", "DevTools", "Lighthouse", "LCP", "INP", "CLS", "CrUX", "Manifest", "MV3", "CSP",
    "devtools", "inspectedWindow", "TensorFlow", "Keras", "TensorBoard", "SavedModel", "TFLite",
    "FlatBuffer", "GradientTape", "TPU", "TPUs", "Quantization", "quantization", "quantizes",
    "Googlebot", "SEO", "crawling", "Canonicalization", "canonical", "Sitemap", "Sitemaps", "sitemaps",
    "Search", "Rich", "snippets", "Snippet", "Flutter", "StatelessWidget", "StatefulWidget",
    "BuildContext", "InheritedWidget", "Provider", "Riverpod", "BLoC", "setState", "MediaQuery",
    "Navigator", "ephemeral", "Ephemeral", "Safe", "Browsing", "Incognito", "TLS", "SSL", "HTTPS",
    "2FA", "Play", "Protect", "Proactive", "proactive", "Kubernetes", "GKE", "Pods", "Autopilot",
    "Workload", "BigQuery", "Nearline", "Coldline", "Archive", "Preemptible", "Pub", "Sub",
    "Petabyte", "petabyte", "petabytes", "PageRank", "MapReduce", "DeepMind", "AlphaFold",
    "AlphaGo", "Evoformer", "Gemma", "hyperlinked", "hyperlinks", "ASICs", "serverless",
    "subcollections", "federated", "declarative", "synchronization", "telemetries", "telemetry",
    "partitioning", "clustering", "deploys", "decouples", "ingests", "analytics",
]

# Compact 22-word connected 2-sentence paragraphs so 150K sweep fits cleanly on CPU
CONCISE_22_TEMPLATES = (
    (
        "{w0} connects {w1}, {w2}, and {w3} while {w4} supports {w5}, {w6}, and {w7} across {w8}, {w9}, and {w10}. "
        "Because {w11} clarifies {w12} and {w13}, joining {w14}, {w15}, {w16}, {w17}, {w18}, {w19}, and {w20} explains {w21}."
    ),
    (
        "In conversation, {w0} relates {w1} to {w2} as {w3} bridges {w4}, {w5}, {w6}, and {w7} alongside {w8}, {w9}, and {w10}. "
        "Therefore, combining {w11}, {w12}, and {w13} with {w14}, {w15}, {w16}, {w17}, {w18}, {w19}, and {w20} strengthens {w21}."
    ),
    (
        "Clear writing pairs {w0} and {w1} with {w2}, {w3}, and {w4} while {w5} links {w6}, {w7}, {w8}, {w9}, and {w10}. "
        "Meanwhile, organizing {w11}, {w12}, {w13}, and {w14} beside {w15}, {w16}, {w17}, {w18}, {w19}, and {w20} guides {w21}."
    ),
)


def gather_next_50k_words(existing_vocab: dict, google_texts: list[str], needed_count: int = 50000):
    """Gather exact 50,000 new unique clean words beyond the existing 100,000 IDs."""
    clean_re = re.compile(r"^[a-z]{2,22}$")
    vowel_re = re.compile(r"[aeiouy]")
    alpha_re = re.compile(r"[A-Za-z]+")

    ordered = []
    seen = set(existing_vocab.keys())

    def _add(w):
        if w and w not in seen:
            seen.add(w)
            ordered.append(w)

    # 1. Google concepts, product names & exact tokens from extended Google corpus
    for w in GOOGLE_PROPER_AND_CONCEPT_SEEDS:
        for part in StarVWordIDTokenizer.split_words(w):
            _add(part)
            if part.lower() != part:
                _add(part.lower())
    for txt in google_texts:
        for tok in StarVWordIDTokenizer.split_words(txt):
            _add(tok)
            if tok.lower() != tok:
                _add(tok.lower())

    # 2. Clean prose/code words across Python stdlib + purelib (.py, .pyi, .md, .rst, .txt)
    freq = Counter()
    for root in (
        Path(sysconfig.get_path("stdlib")),
        Path(sysconfig.get_path("purelib")),
    ):
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.suffix not in (".py", ".pyi", ".md", ".rst", ".txt") or "__pycache__" in p.parts:
                continue
            try:
                src = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for w in alpha_re.findall(src):
                lw = w.lower()
                if clean_re.match(lw) and vowel_re.search(lw):
                    freq[lw] += 1

    for w, _ in freq.most_common():
        if len(ordered) >= needed_count:
            break
        _add(w)

    # 3. Clean capitalized sentence-starter forms if additional words are needed to hit 50,000
    if len(ordered) < needed_count:
        cap_candidates = [
            w.capitalize()
            for w in list(existing_vocab.keys()) + list(ordered)
            if w.isalpha() and w.islower() and len(w) >= 2
        ]
        for w in cap_candidates:
            if len(ordered) >= needed_count:
                break
            _add(w)

    return ordered[:needed_count]


def build_silver_v4_pretrain_corpus(tokenizer: StarVWordIDTokenizer):
    docs = []
    seen_texts = set()

    def _add_doc(source, topic, text):
        cleaned = " ".join(str(text).split())
        if len(cleaned) < 12 or cleaned in seen_texts:
            return
        seen_texts.add(cleaned)
        docs.append({"source": source, "topic": topic, "text": cleaned})

    # 1. Composition & syntax connection principles
    for topic, text in COMPOSITION_PARAGRAPHS:
        _add_doc("composition_guide", topic, text)

    # 2. Extended Google public documentation articles (full + split paragraphs)
    for article in GOOGLE_EXTENDED_CONCEPTS:
        _add_doc(article["source"], article["topic"], article["text"])
        paras = [p.strip() for p in re.split(r"\n+", article["text"]) if p.strip()]
        for idx, para in enumerate(paras, start=1):
            _add_doc(article["source"], f"{article['topic']} (part {idx})", para)

    # 3. Earlier curated Google public-doc + StarV prose documents
    if BRAIN_PRETRAIN_CORPUS_PATH.exists():
        with BRAIN_PRETRAIN_CORPUS_PATH.open("r", encoding="utf-8") as h:
            for line in h:
                if not line.strip():
                    continue
                rec = json.loads(line)
                _add_doc(rec.get("source", "pretrain"), rec.get("topic", "general"), rec.get("text", ""))

    # 4. Track covered IDs across all natural prose documents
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

    # 5. Cover every remaining word ID across 150,000 in connected 2-sentence paragraphs
    group_size = 22
    num_templates = len(CONCISE_22_TEMPLATES)
    num_groups = (len(uncovered_words) + group_size - 1) // group_size
    fallback_pool = ["Google", "sentence", "paragraph", "domain", "concept", "knowledge"]

    for g_idx in range(num_groups):
        chunk = uncovered_words[g_idx * group_size : (g_idx + 1) * group_size]
        pad_i = 0
        while len(chunk) < group_size:
            chunk.append(fallback_pool[pad_i % len(fallback_pool)])
            pad_i += 1
        tpl = CONCISE_22_TEMPLATES[g_idx % num_templates]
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

    SILVER_V4_PRETRAIN_CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SILVER_V4_PRETRAIN_CORPUS_PATH.open("w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")

    return docs, len(non_special_ids), len(non_special_ids) - len(missing_ids), missing_ids


def main():
    tok = StarVWordIDTokenizer.load(SILVER_V3_TOKENIZER_PATH)
    base_snapshot = dict(tok.vocab)
    if len(base_snapshot) != 100000:
        raise RuntimeError(f"Expected 100,000 V3 base tokens, found {len(base_snapshot)}.")

    google_texts = [f"{a['topic']} {a['text']}" for a in GOOGLE_EXTENDED_CONCEPTS]
    next_words = gather_next_50k_words(base_snapshot, google_texts, needed_count=50000)
    total_vocab = tok.extend_vocabulary(next_words, target_vocab_size=150000)
    if total_vocab != 150000:
        raise RuntimeError(f"Expected exact 150,000-word vocabulary, got {total_vocab}.")

    for k, v in base_snapshot.items():
        if tok.vocab.get(k) != v:
            raise AssertionError(f"V3 token ID changed for {k!r}: {v} -> {tok.vocab.get(k)}")

    tok.save(SILVER_V4_TOKENIZER_PATH)
    docs, total_non_special, covered_count, missing_ids = build_silver_v4_pretrain_corpus(tok)

    print(f"Starv Silver-2 150K tokenizer saved: {SILVER_V4_TOKENIZER_PATH} (vocab_size={total_vocab})")
    print(f"Preserved V3 IDs: {len(base_snapshot)} | Added new Word IDs: {total_vocab - len(base_snapshot)}")
    print(f"Pre-training docs written: {len(docs)} -> {SILVER_V4_PRETRAIN_CORPUS_PATH}")
    print(
        f"Vocabulary ID coverage in corpus: {covered_count}/{total_non_special} "
        f"({100.0 * covered_count / max(1, total_non_special):.2f}%), missing={len(missing_ids)}"
    )


if __name__ == "__main__":
    main()
