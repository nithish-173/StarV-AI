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

PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_brain_google_pretrain.jsonl"
TOKENIZER_52K_PATH = PROJECT_ROOT / "ai_core" / "starv_brain_52k_tokenizer.json"

# Curated multi-paragraph pre-training documents grounded in verified public Google
# documentation summaries retrieved via web search across 8 official Google domains.
GOOGLE_PUBLIC_DOCS_ARTICLES = [
    {
        "source": "ai.google.dev",
        "topic": "Transformers, Self-Attention, and Gemini API",
        "text": (
            "The Transformer architecture introduced in the 2017 paper Attention Is All You Need "
            "replaced recurrent sequence processing with parallel self-attention layers. Self-attention "
            "computes query, key, and value projections so every token in a sequence can directly "
            "attend to context across earlier tokens. Multi-head attention runs several independent "
            "attention heads in parallel, allowing the model to track grammar, entity references, "
            "and long-range dependencies at the same time.\n"
            "Modern language models convert text into integer token IDs using a tokenizer, map each "
            "token ID into a dense embedding vector, apply positional encoding such as rotary "
            "embeddings, and predict the next token probability distribution across the vocabulary.\n"
            "Google Gemini models build on native multimodality and long context windows for text, "
            "code, audio, images, and video. Developers interact with Gemini using the Interactions "
            "API and official google-genai Python or JavaScript SDKs across Flash and Pro model tiers, "
            "along with the Embeddings API (gemini-embedding-2), Decisions API, Live API for low-latency "
            "streaming, and machine-readable documentation served via llms.txt."
        ),
    },
    {
        "source": "developers.google.com",
        "topic": "HTTP Caching, REST Idempotency, and Service Workers",
        "text": (
            "HTTP caching improves web performance and reduces server load by reusing previously "
            "fetched responses when safe. The Cache-Control header defines how browsers, proxies, "
            "and CDNs store content. Static hashed assets can use public, max-age=31536000, immutable, "
            "while dynamic or sensitive resources use no-cache to require server revalidation or "
            "no-store to prohibit persistent caching.\n"
            "Conditional requests combine an ETag validator with the If-None-Match request header. "
            "When content has not changed, the origin server replies with HTTP 304 Not Modified and "
            "an empty body, saving bandwidth. Safe idempotent REST methods such as GET and HEAD are "
            "cacheable by default, and Vary headers keep separate cached variants by Accept-Encoding "
            "or Accept-Language.\n"
            "On the client side, Service Workers manage Cache Storage using strategies like "
            "Cache-First for static assets, Network-First for fresh pages, and Stale-While-Revalidate "
            "to serve cached responses instantly while refreshing them in the background. API gateways "
            "such as Apigee also support ResponseCache policies for high-throughput endpoints."
        ),
    },
    {
        "source": "web.dev",
        "topic": "Semantic HTML5, Responsive CSS, and Web Accessibility",
        "text": (
            "Modern web pages rely on semantic HTML5 landmarks including header, nav, main, section, "
            "article, and footer so browsers and screen readers clearly understand document structure. "
            "Responsive web design starts with a viewport meta tag, fluid widths, responsive images "
            "using srcset and sizes attributes, and explicit width and height ratios to prevent "
            "cumulative layout shift.\n"
            "CSS Flexbox handles one-dimensional layouts along a row or column axis, while CSS Grid "
            "and Subgrid organize two-dimensional page structures using fr units, minmax tracks, "
            "clamp typography, and aspect-ratio boxes. Container queries allow components to adapt "
            "to their parent container size rather than only the global browser viewport.\n"
            "Accessible web applications support keyboard focus navigation, readable text at 400 percent "
            "zoom, strong WCAG color contrast, reduced-motion media preferences, progressive JavaScript "
            "enhancement, and efficient lazy loading with IntersectionObserver."
        ),
    },
    {
        "source": "cloud.google.com",
        "topic": "Tokenization, Pre-training, Fine-Tuning, and RAG",
        "text": (
            "Before a neural language model processes human language, a tokenizer splits text into "
            "discrete tokens mapped to integer vocabulary IDs. Common approaches include word-level "
            "vocabularies, Byte Pair Encoding, and WordPiece subwords. Each token ID indexes into an "
            "embedding table where semantically related words occupy nearby regions of vector space.\n"
            "Self-supervised pre-training teaches a base model grammar, facts, and reasoning patterns "
            "by predicting the next token across large collections of unlabeled prose and documentation. "
            "Because pre-training optimizes general text completion, post-training is required to shape "
            "helpful conversational behavior.\n"
            "Post-training includes supervised fine-tuning on curated instruction and natural conversation "
            "pairs, as well as preference alignment such as RLHF. When tasks need up-to-date private facts "
            "rather than static weights, Retrieval-Augmented Generation fetches relevant context before "
            "answering."
        ),
    },
    {
        "source": "support.google.com",
        "topic": "Account Security, Passkeys, and Two-Step Verification",
        "text": (
            "Strong account protection replaces weak reusable passwords with phishing-resistant passkeys "
            "that verify identity through local device biometrics, PINs, or cryptographic keys. Passkeys "
            "only authenticate against the genuine domain, preventing credential theft on fake websites.\n"
            "Two-step verification adds a second authentication factor beyond a password. Physical "
            "security keys, Google Prompts on trusted phones, and time-based authenticator apps offer "
            "stronger security than SMS text codes, which can be vulnerable to SIM swapping.\n"
            "Users should maintain verified recovery emails and recovery phone numbers, periodically "
            "review connected third-party app permissions in Security Checkup, and consider the Advanced "
            "Protection Program for high-risk accounts."
        ),
    },
    {
        "source": "developer.android.com",
        "topic": "Android Architecture, Jetpack Compose, Lifecycles, and ADB",
        "text": (
            "Modern Android applications recommend a single-activity architecture paired with Jetpack "
            "Compose declarative UI and Navigation components. Every Android app declares components and "
            "permissions in AndroidManifest.xml and coordinates screen lifecycles across callbacks such "
            "as onCreate, onStart, and onResume.\n"
            "ViewModel components preserve UI state cleanly across configuration changes like screen "
            "rotation, while the back stack tracks navigation history. Explicit intents launch known "
            "internal screens or services directly, whereas implicit intents ask the system to match "
            "an action with capable installed apps.\n"
            "Developers inspect and debug devices with Android Debug Bridge (adb) over USB or wireless "
            "QR pairing, run shell diagnostics with adb shell, and verify screen flows with automated "
            "ActivityScenario tests."
        ),
    },
    {
        "source": "workspace.google.com",
        "topic": "Google Workspace Collaboration, Docs, Gmail, Tasks, and Calendar",
        "text": (
            "Productivity tools in Google Workspace connect written documents, email, cloud files, task "
            "lists, and calendars into one workflow. In Google Docs, teams can insert an email draft "
            "building block directly in a document, edit recipients and subject lines collaboratively, "
            "and export directly into Gmail. Smart Compose and Smart Reply speed up routine replies.\n"
            "Sharing Google Drive links instead of static email attachments keeps one authoritative "
            "version with clear view, comment, or edit permissions. Actionable emails can convert directly "
            "into Google Tasks with due dates, recurring schedules, and shared workspace lists.\n"
            "Effective Google Calendar time-blocking groups deep work into dedicated blocks, applies color "
            "categories to meetings versus focus hours, and uses short five to ten minute reminders."
        ),
    },
    {
        "source": "sustainability.google",
        "topic": "Carbon-Free Energy, AI Compute Efficiency, and Water Stewardship",
        "text": (
            "Operating cloud and AI data centers responsibly requires matching electricity demand with "
            "24/7 carbon-free energy on local power grids every hour of the day. Clean energy portfolios "
            "combine solar, wind, hydro, geothermal, and advanced clean technologies alongside custom TPU "
            "hardware engineered for high performance per watt.\n"
            "Data center cooling must also account for local watershed health. Selecting air cooling, "
            "recycled water, or reclaimed industrial water reduces strain on municipal freshwater supplies "
            "while targeting full watershed replenishment.\n"
            "Measuring compute efficiency, grid carbon intensity, and cooling water impact together helps "
            "software teams train and serve models with lower environmental footprint."
        ),
    },
]

# Everyday conversational and general-English vocabulary seeds guaranteed to exist
# alongside the domain corpus so everyday phrasing stays completely <UNK>-free.
CONVERSATION_CORE_SEEDS = [
    "hello", "hi", "hey", "good", "morning", "afternoon", "evening", "night",
    "how", "are", "you", "doing", "today", "thanks", "thank", "please", "welcome",
    "sure", "yes", "no", "maybe", "okay", "ok", "great", "awesome", "wonderful",
    "sorry", "excuse", "pardon", "understand", "understood", "clear", "simple",
    "simply", "help", "assist", "explain", "describe", "tell", "show", "give",
    "make", "take", "keep", "find", "check", "start", "stop", "save", "load",
    "happy", "glad", "ready", "calm", "friendly", "helpful", "polite", "clearer",
    "follow", "question", "answer", "conversation", "natural", "everyday", "chat",
    "i'm", "you're", "we're", "they're", "it's", "that's", "what's", "who's",
    "where's", "when's", "why's", "how's", "there's", "here's", "let's",
    "don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "couldn't",
    "shouldn't", "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't",
    "hadn't", "i've", "you've", "we've", "they've", "i'll", "you'll", "we'll",
    "they'll", "i'd", "you'd", "we'd", "they'd",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "first", "second", "third", "next", "previous", "before", "after", "while",
    "because", "although", "however", "therefore", "meanwhile", "actually",
    "usually", "always", "never", "sometimes", "often", "rarely", "already",
    "still", "soon", "now", "then", "here", "there", "everywhere", "someone",
    "anyone", "everyone", "something", "anything", "everything", "nothing",
    "example", "reason", "step", "steps", "idea", "plan", "goal", "note",
    "notes", "task", "tasks", "reminder", "summary", "detail", "details",
    "coffee", "tea", "water", "sleep", "walk", "exercise", "weekend", "family",
    "friend", "friends", "home", "work", "study", "learn", "learning", "practice",
    "project", "problem", "solution", "mistake", "fix", "fixed", "working",
    "better", "best", "faster", "easier", "cleaner", "safer", "smaller", "larger",
    "overwhelmed", "today's", "drink", "bedtime", "arranging", "lining",
    "fridge", "restaurant", "chatbot", "passkey", "pronouns", "rambling", "spoofed",
    ".", ",", "!", "?", ":", ";", "-", "(", ")", "[", "]", "{", "}", "'", "\"", "/", "%", "+", "=", "@", "#", "&", "*", "_",
]

# High-frequency everyday conversation pairs used both for vocabulary anchoring
# and later referenced in Step 4 post-training.
EVERYDAY_VOCAB_SENTENCES = [
    "Hello! How are you doing today? I'm doing well and ready to help you.",
    "Could you explain that more simply so it is easy to remember?",
    "That makes sense! Thank you for breaking down each step clearly.",
    "Let's walk through a practical example together from start to finish.",
    "Sure thing! Ask anytime if you want more detail or another example.",
    "Remember to stay hydrated, take short breaks, and keep your schedule realistic.",
    "If something looks confusing at first, start with the smallest working piece.",
    "I can help organize notes, summarize concepts, explain code, or brainstorm ideas.",
    "Notice how earlier context changes what a follow-up question means in dialogue.",
    "When comparing two options, look at speed, reliability, cost, and ease of maintenance.",
]


def _extract_prose_paragraphs(text):
    return [p.strip() for p in re.split(r"\n+", str(text)) if p.strip()]


def build_pretrain_documents():
    """Assemble curated Google public-docs + local StarV prose documents."""
    docs = []
    seen_texts = set()

    def _add(source, topic, text):
        cleaned = " ".join(str(text).split())
        if len(cleaned) < 20:
            return
        if cleaned in seen_texts:
            return
        seen_texts.add(cleaned)
        docs.append({"source": source, "topic": topic, "text": cleaned})

    # 1. Google public documentation articles (split cleanly at paragraph level + full overview)
    for article in GOOGLE_PUBLIC_DOCS_ARTICLES:
        _add(article["source"], article["topic"], article["text"])
        for idx, para in enumerate(_extract_prose_paragraphs(article["text"]), start=1):
            _add(article["source"], f"{article['topic']} (part {idx})", para)

    # 2. Local StarV knowledge.json descriptions
    knowledge_path = PROJECT_ROOT / "knowledge" / "knowledge.json"
    if knowledge_path.exists():
        data = json.loads(knowledge_path.read_text(encoding="utf-8"))
        for topic, payload in data.items():
            desc = ""
            if isinstance(payload, dict):
                desc = payload.get("description", "")
            elif isinstance(payload, str):
                desc = payload
            if desc:
                _add("local_knowledge", topic, f"{topic}: {desc}")

    # 3. Local StarV v2 factual explanations (converted to standalone informative prose)
    v2_corpus = PROJECT_ROOT / "learning" / "dataset" / "starv_llm_v2_corpus.jsonl"
    if v2_corpus.exists():
        with v2_corpus.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                answer = str(rec.get("answer", "")).strip()
                domain = str(rec.get("domain", "general"))
                if len(answer.split()) >= 8:
                    _add(f"local_corpus:{domain}", domain, answer)

    return docs


def gather_supplementary_real_words(priority_texts):
    """
    Collect up to ~80,000 genuine clean English/technical words ranked by frequency
    from Python standard-library docstrings/comments, local StarV datasets, and
    everyday word/number seeds so build_vocabulary hits exact 52,000 real words.
    """
    clean_word_re = re.compile(r"^[a-z]{2,20}$")
    vowel_re = re.compile(r"[aeiouy]")
    alpha_scan = re.compile(r"[A-Za-z]+")

    freq = Counter()

    # Include local training_data.jsonl / paraphrase_pairs.jsonl prose words
    for rel in (
        "learning/dataset/training_data.jsonl",
        "learning/dataset/paraphrase_pairs.jsonl",
        "learning/dataset/starv_llm_v2_corpus.jsonl",
    ):
        fp = PROJECT_ROOT / rel
        if fp.exists():
            raw = fp.read_text(encoding="utf-8", errors="ignore")
            for w in alpha_scan.findall(raw):
                lw = w.lower()
                if clean_word_re.match(lw) and vowel_re.search(lw):
                    freq[lw] += 3

    # Extract prose comments and docstrings from Python 3.12 stdlib
    stdlib_dir = Path(sysconfig.get_path("stdlib"))
    string_comment_re = re.compile(
        r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|#[^\n]*'
    )
    for py_path in stdlib_dir.rglob("*.py"):
        if "test" in py_path.parts or "__pycache__" in py_path.parts:
            continue
        try:
            src = py_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for block in string_comment_re.findall(src):
            for w in alpha_scan.findall(block):
                lw = w.lower()
                if clean_word_re.match(lw) and vowel_re.search(lw):
                    freq[lw] += 1

    # Also include capitalized forms for the highest-frequency English prose words
    ordered = []
    seen = set()

    def _push(word):
        if word and word not in seen:
            seen.add(word)
            ordered.append(word)

    for w in CONVERSATION_CORE_SEEDS:
        _push(w)
        if w.isalpha() and w.islower():
            _push(w.capitalize())

    for n in range(0, 1001):
        _push(str(n))
    for yr in range(1980, 2035):
        _push(str(yr))

    # Top frequency clean words from stdlib docstrings/comments + local JSONL
    top_words = [w for w, _ in freq.most_common(65000)]
    for w in top_words:
        _push(w)
    for w in top_words[:6000]:
        _push(w.capitalize())

    # Include lower-frequency remaining clean stdlib words if still under margin
    purelib_dir = Path(sysconfig.get_path("purelib"))
    if len(ordered) < 60000 and purelib_dir.exists():
        pkg_freq = Counter()
        for py_path in purelib_dir.rglob("*.py"):
            if "test" in py_path.parts or "__pycache__" in py_path.parts:
                continue
            try:
                src = py_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for block in string_comment_re.findall(src):
                for w in alpha_scan.findall(block):
                    lw = w.lower()
                    if clean_word_re.match(lw) and vowel_re.search(lw):
                        pkg_freq[lw] += 1
        for w, _ in pkg_freq.most_common(30000):
            _push(w)

    return ordered


def main():
    docs = build_pretrain_documents()
    PRETRAIN_CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PRETRAIN_CORPUS_PATH.open("w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")

    priority_texts = (
        [d["text"] for d in docs]
        + [d["topic"] for d in docs]
        + list(EVERYDAY_VOCAB_SENTENCES)
        + list(CONVERSATION_CORE_SEEDS)
    )
    supplementary_words = gather_supplementary_real_words(priority_texts)

    tokenizer = StarVWordIDTokenizer()
    vocab_size = tokenizer.build_vocabulary(
        priority_texts=priority_texts,
        supplementary_words=supplementary_words,
        target_vocab_size=52000,
    )
    if vocab_size != 52000:
        raise RuntimeError(
            f"Expected exact 52,000-word vocabulary, got {vocab_size}."
        )

    tokenizer.save(TOKENIZER_52K_PATH)

    # Verify <UNK> rate on Google docs and everyday conversation seed sentences
    unk_id = tokenizer.vocab["<UNK>"]
    google_texts = [a["text"] for a in GOOGLE_PUBLIC_DOCS_ARTICLES] + EVERYDAY_VOCAB_SENTENCES
    total_toks = 0
    unk_toks = 0
    for txt in google_texts:
        ids = tokenizer.encode(txt, add_bos=False, add_eos=False)
        total_toks += len(ids)
        unk_toks += sum(1 for tid in ids if tid == unk_id)

    sample = "Hello! How does HTTP Cache-Control with ETag work today?"
    sample_ids = tokenizer.encode(sample, add_bos=True, add_eos=True)
    sample_dec = tokenizer.decode(sample_ids)

    print(f"Pre-training docs written: {len(docs)} -> {PRETRAIN_CORPUS_PATH}")
    print(f"Google public-doc sources: {len(GOOGLE_PUBLIC_DOCS_ARTICLES)} domains")
    print(f"52K Word-ID tokenizer saved: {TOKENIZER_52K_PATH} (vocab_size={vocab_size})")
    print(f"Supplementary word candidates available: {len(supplementary_words)}")
    print(f"Google+conversation seed UNK tokens: {unk_toks}/{total_toks}")
    print(f"Sample encode len={len(sample_ids)}, decode={sample_dec!r}")


if __name__ == "__main__":
    main()
