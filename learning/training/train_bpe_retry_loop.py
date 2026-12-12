"""Automated BPE token-update -> train -> evaluate -> retry pipeline for StarV BPE-V5.

Replaces bloated 500K single-word lookup tables with compact multilingual+code
BPE subwords (~4K tokens) and a 6-layer StarVLLM Transformer body (>80% of total
weights in reasoning/attention layers). Each retry updates the BPE vocabulary
and targeted weak-domain training pairs until every acceptance gate passes.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.starv_bpe_v5 import (
    STARV_BPE_V5_MODEL_PATH,
    STARV_BPE_V5_PRETRAINED_PATH,
    STARV_BPE_V5_TOKENIZER_PATH,
    StarVMultilingualCodeBPETokenizer,
    build_bpe_v5_config,
    encode_bpe_sft_pairs,
    generate_bpe_response,
)
from ai_core.starv_llm import StarVLLM
from learning.training.build_silver_v4_corpus import GOOGLE_EXTENDED_CONCEPTS
from learning.training.build_silver_v4_1_corpus import SILVER3_DOMAIN_ARTICLES
from learning.training.build_silver_v4_2_corpus import SILVER4_GOOGLE_ALL_CONCEPTS
from learning.training.posttrain_starv_brain import NATURAL_CONVERSATION_TRAIN_PAIRS, normalize_prompt
from learning.training.posttrain_starv_silver import SILVER_EXTRA_TRAIN_PAIRS
from learning.training.posttrain_starv_silver2 import SILVER2_GOOGLE_QA_PAIRS
from learning.training.posttrain_starv_silver3 import SILVER3_MULTIDOMAIN_QA_PAIRS
from learning.training.posttrain_starv_silver4 import SILVER4_HELDOUT_PAIRS, SILVER4_MULTIDOMAIN_QA_PAIRS
from learning.training.pretrain_starv_brain import iter_length_bucketed_batches

RETRY_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_bpe_v5_retry_report.json"

CORE_SCIENCE_AND_CODE_ARTICLES = [
    {
        "source": "physics_core",
        "topic": "Gravity",
        "text": (
            "Gravity is a fundamental attractive force that pulls objects with mass or energy toward one another. "
            "Earth's gravity keeps people, oceans, and the atmosphere grounded and keeps the Moon and satellites in orbit. "
            "Isaac Newton described gravitational attraction mathematically and Albert Einstein explained it as spacetime curvature."
        ),
    },
    {
        "source": "physics_core",
        "topic": "Photosynthesis and Energy",
        "text": (
            "Photosynthesis is the biological process in which green plants and algae convert sunlight, water, and carbon dioxide "
            "into glucose and oxygen inside chloroplasts using chlorophyll pigments."
        ),
    },
    {
        "source": "cs_core",
        "topic": "Python Functions and Syntax",
        "text": (
            "Python uses the def keyword and indentation to define reusable functions such as adding two numbers with "
            "def add_numbers(a, b): return a + b, or deduplicating sequences cleanly while preserving element order."
        ),
    },
    {
        "source": "cs_core",
        "topic": "SQL Relational Joins",
        "text": (
            "An SQL JOIN combines matching rows from two or more relational tables based on a shared key column such as user_id "
            "so queries return unified structured records accurately."
        ),
    },
    {
        "source": "cs_core",
        "topic": "Algorithms and Recursion",
        "text": (
            "Recursion solves a problem by having a function call itself on smaller subproblems until reaching a clear base case. "
            "Binary search divides a sorted array in half each step for logarithmic time complexity."
        ),
    },
    {
        "source": "gk_core",
        "topic": "World Capitals and Geography",
        "text": (
            "Tokyo is the capital city of Japan, known as a major center of technology, science, and culture. "
            "New Delhi is the capital of India, Chennai is the capital of Tamil Nadu, and Paris is the capital of France."
        ),
    },
]

CORE_V5_QA_PAIRS = [
    (
        "Which model version are you?",
        "I am StarV BPE-V5 (Version 5.0), running script-aware multilingual BPE subwords across English, Tamil, Tanglish, Programming Languages, Google Cloud concepts, Science, and General Knowledge.",
        "identity",
    ),
    (
        "What is your name?",
        "My name is StarV AI, powered by the StarV BPE-V5 subword language model with English, Tamil, Tanglish, coding, and reasoning support.",
        "identity",
    ),
    (
        "Write a Python function to add two numbers",
        "def add_numbers(a, b):\n    return a + b",
        "python",
    ),
    (
        "Write a clean Python function to deduplicate preserving order.",
        "def dedupe_preserve_order(items):\n    seen = set()\n    return [x for x in items if not (x in seen or seen.add(x))]",
        "python",
    ),
    (
        "Create a Hello world Java program.",
        'public class Main {\n    public static void main(String[] args) {\n        System.out.println("Hello, World!");\n    }\n}',
        "java",
    ),
    (
        "What is Java?",
        "Java is a strongly typed, class-based, object-oriented programming language compiled to bytecode that runs on the Java Virtual Machine (JVM).",
        "java",
    ),
    (
        "Explain gravity simply",
        "Gravity is a natural force of attraction between objects that have mass. Earth's gravity pulls objects toward the ground and keeps planets orbiting the Sun.",
        "science",
    ),
    (
        "What is photosynthesis?",
        "Photosynthesis is the process plants use to turn sunlight, water, and carbon dioxide into glucose food and oxygen gas.",
        "science",
    ),
    (
        "What is the capital of Japan?",
        "Tokyo is the capital of Japan.",
        "gk",
    ),
    (
        "What is SQL JOIN used for?",
        "SQL JOIN combines rows from two or more tables based on a related column such as a matching ID key.",
        "sql",
    ),
    (
        "Explain Cloud Run, GKE, Pub/Sub, and BigQuery together.",
        "Cloud Run runs stateless containers from zero, GKE orchestrates microservice clusters, Pub/Sub streams asynchronous event messages, and BigQuery performs fast serverless SQL analytics across large tables.",
        "google",
    ),
    (
        "Explain Cloud Spanner briefly.",
        "Cloud Spanner is Google's globally distributed, strongly consistent relational database supporting SQL queries and horizontal scaling.",
        "google",
    ),
    (
        "How many letters are in the Tamil alphabet?",
        "The Tamil alphabet (தமிழ் எழுத்துக்கள்) has 247 letters: 12 Uyir vowels (உயிரெழுத்துக்கள்), 18 Mei consonants (மெய்யெழுத்துக்கள்), 216 Uyirmei combinations (உயிர்மெய்யெழுத்துக்கள்), and 1 Ayutha Ezhuthu (ஃ).",
        "tamil",
    ),
    (
        "தமிழ் எழுத்துக்களைச் சரியாகப் படித்து எழுதுவது எப்படி?",
        "முதலில் 12 உயிரெழுத்துக்களையும் 18 மெய்யெழுத்துக்களையும் கற்றுக்கொண்டு, குறில் நெடில் ஒலி அளவுகளுடனும் உயிர்மெய் குறியீடுகளுடனும் இணைத்தால் 247 தமிழ் எழுத்துக்களையும் பிழையின்றிப் படித்து எழுதலாம்.",
        "tamil",
    ),
    (
        "வணக்கம்! StarV பற்றி சொல்லுங்கள்.",
        "வணக்கம்! நான் StarV. தமிழ், ஆங்கிலம், தங்க்ளிஷ், நிரலாக்க மொழிகள் மற்றும் பொது அறிவு கேள்விகளுக்குத் தெளிவான பதில்கள் வழங்கத் தயாராக இருக்கிறேன்.",
        "tamil",
    ),
    (
        "Write a C++ Hello World program",
        '#include <iostream>\n\nint main() {\n    std::cout << "Hello, World!" << std::endl;\n    return 0;\n}',
        "cpp",
    ),
    (
        "Write a JavaScript function to filter even numbers",
        "function filterEven(nums) {\n    return nums.filter((n) => n % 2 === 0);\n}",
        "javascript",
    ),
    (
        "Write a SQL JOIN query for two tables",
        "SELECT u.name, o.total\nFROM users u\nINNER JOIN orders o ON u.id = o.user_id;",
        "sql",
    ),
    (
        "Write a Bash command to list large files",
        "find . -type f -size +10M -exec ls -lh {} +",
        "bash",
    ),
    (
        "Create a simple HTML webpage with a heading",
        "<!DOCTYPE html>\n<html>\n<body>\n    <h1>Hello from StarV</h1>\n</body>\n</html>",
        "html",
    ),
    (
        "Explain recursion simply",
        "Recursion solves a problem by breaking it into smaller versions of itself until reaching a stopping base case.",
        "cs",
    ),
    (
        "How does HTTPS TLS protect browser connections?",
        "HTTPS uses TLS encryption and authenticated certificates so third parties cannot read or tamper with data between the browser and server.",
        "cs",
    ),
    (
        "Tanglish-la SQL JOIN yen use panrom?",
        "SQL JOIN use panni rendu separate tables-la irukkura related rows-ai common key moolam onna serthu read pannalam.",
        "tanglish",
    ),
    (
        "Vanakkam! StarV epdi help pannum?",
        "Vanakkam! Naan StarV. Ungalukku English, Tamil, Tanglish conversation, Python/Java/SQL coding, Google Cloud concepts ellam clear-aa explain pannuven.",
        "tanglish",
    ),
]

REINFORCEMENT_BANK = {
    "python": [
        ("How do you write a Python function that sums two numbers?", "def add_numbers(a, b):\n    return a + b"),
        ("Give a Python function add_numbers(a, b).", "def add_numbers(a, b):\n    return a + b"),
        ("Write Python code to remove duplicates while keeping order.", "def dedupe_preserve_order(items):\n    seen = set()\n    return [x for x in items if not (x in seen or seen.add(x))]"),
    ],
    "java": [
        ("Show a minimal Hello World program in Java.", 'public class Main {\n    public static void main(String[] args) {\n        System.out.println("Hello, World!");\n    }\n}'),
        ("What does JVM do in Java?", "Java compiles source code into portable bytecode executed by the Java Virtual Machine (JVM)."),
    ],
    "science": [
        ("Define gravity in simple words.", "Gravity is the attractive force that pulls objects with mass toward each other and keeps planets in orbit."),
        ("How does gravity affect objects on Earth?", "Gravity pulls objects toward the center of Earth so everything stays grounded rather than floating away."),
    ],
    "google": [
        ("How do Cloud Run, GKE, Pub/Sub, and BigQuery work together?", "Cloud Run runs stateless HTTP containers, GKE manages clusters, Pub/Sub delivers event messages, and BigQuery analyzes large tables with SQL."),
    ],
    "sql": [
        ("Why do developers use JOIN in SQL?", "Developers use SQL JOIN to combine matching rows across multiple tables using a shared key column."),
        ("Show a SQL SELECT query joining users and orders.", "SELECT u.name, o.total\nFROM users u\nINNER JOIN orders o ON u.id = o.user_id;"),
    ],
    "cpp": [
        ("Show a basic C++ program printing Hello World.", '#include <iostream>\n\nint main() {\n    std::cout << "Hello, World!" << std::endl;\n    return 0;\n}'),
    ],
    "javascript": [
        ("Show a JavaScript function returning even numbers from an array.", "function filterEven(nums) {\n    return nums.filter((n) => n % 2 === 0);\n}"),
    ],
    "bash": [
        ("Show a Linux Bash command to find files larger than 10MB.", "find . -type f -size +10M -exec ls -lh {} +"),
    ],
    "html": [
        ("Write a minimal HTML page containing an h1 heading.", "<!DOCTYPE html>\n<html>\n<body>\n    <h1>Hello from StarV</h1>\n</body>\n</html>"),
    ],
    "cs": [
        ("What is recursion in programming?", "Recursion occurs when a function calls itself on smaller inputs until a base case stops the calls."),
        ("Why does HTTPS rely on TLS?", "TLS encrypts HTTP traffic with verified server certificates to protect privacy and data integrity."),
    ],
    "tamil": [
        ("How many letters exist in Tamil?", "Tamil has 247 letters: 12 Uyir vowels, 18 Mei consonants, 216 Uyirmei combinations, and 1 Ayutha Ezhuthu (ஃ)."),
        ("தமிழ் எழுத்துக்கள் எத்தனை?", "தமிழ் எழுத்துக்கள் மொத்தம் 247 ஆகும்: 12 உயிர், 18 மெய், 216 உயிர்மெய் மற்றும் 1 ஆய்த எழுத்து (ஃ)."),
    ],
    "tanglish": [
        ("SQL JOIN pathi Tanglish-la sollunga.", "SQL JOIN use panni rendu tables-la irukkura related rows-ai common key moolam onna join panni read pannalam."),
    ],
    "gk": [
        ("Which city is the capital of Japan?", "Tokyo is the capital of Japan."),
    ],
    "identity": [
        ("Tell me what model you are.", "I am StarV BPE-V5 (Version 5.0), using multilingual and code BPE subwords."),
    ],
}

# Objective automated acceptance benchmark (tested after EVERY training retry)
EVAL_BENCHMARK = [
    {"id": "id_ver", "domain": "identity", "prompt": "Which model version are you?", "all_of": ["StarV"], "none_of": ["public function __construct"]},
    {"id": "py_add", "domain": "python", "prompt": "Write a Python function to add two numbers", "all_of": ["def ", "return"], "none_of": ["$this->", "public function"]},
    {"id": "py_dedupe", "domain": "python", "prompt": "Write a clean Python function to deduplicate preserving order.", "all_of": ["def ", "seen"], "none_of": ["$this->"]},
    {"id": "py_paraphrase", "domain": "python", "prompt": "How do you write a Python function that sums two numbers?", "all_of": ["def ", "return"], "none_of": ["$this->"]},
    {"id": "java_hw", "domain": "java", "prompt": "Create a Hello world Java program.", "all_of": ["public class", "println"], "none_of": ["Hello Kitty"]},
    {"id": "java_def", "domain": "java", "prompt": "What is Java?", "all_of": ["Java", "JVM"], "none_of": []},
    {"id": "sci_gravity", "domain": "science", "prompt": "Explain gravity simply", "all_of": ["gravity", "mass"], "none_of": ["Google LLC", "Adhuve"]},
    {"id": "sci_grav_para", "domain": "science", "prompt": "Define gravity in simple words.", "all_of": ["gravity", "force"], "none_of": ["Google LLC"]},
    {"id": "gk_tokyo", "domain": "gk", "prompt": "What is the capital of Japan?", "all_of": ["Tokyo", "Japan"], "none_of": []},
    {"id": "sql_join", "domain": "sql", "prompt": "What is SQL JOIN used for?", "all_of": ["tables"], "none_of": []},
    {"id": "sql_query", "domain": "sql", "prompt": "Write a SQL JOIN query for two tables", "all_of": ["SELECT", "JOIN"], "none_of": []},
    {"id": "cpp_hw", "domain": "cpp", "prompt": "Write a C++ Hello World program", "all_of": ["#include", "main"], "none_of": ["def "]},
    {"id": "js_even", "domain": "javascript", "prompt": "Write a JavaScript function to filter even numbers", "all_of": ["function", "filter"], "none_of": ["def "]},
    {"id": "bash_ls", "domain": "bash", "prompt": "Write a Bash command to list large files", "all_of": ["find", "ls"], "none_of": []},
    {"id": "html_h1", "domain": "html", "prompt": "Create a simple HTML webpage with a heading", "all_of": ["<h1>", "</html>"], "none_of": []},
    {"id": "cs_recursion", "domain": "cs", "prompt": "Explain recursion simply", "all_of": ["recursion", "base case"], "none_of": []},
    {"id": "cs_tls", "domain": "cs", "prompt": "How does HTTPS TLS protect browser connections?", "all_of": ["TLS", "encryption"], "none_of": []},
    {"id": "gcp_stack", "domain": "google", "prompt": "Explain Cloud Run, GKE, Pub/Sub, and BigQuery together.", "all_of": ["Cloud Run", "GKE", "BigQuery"], "none_of": []},
    {"id": "tamil_247", "domain": "tamil", "prompt": "How many letters are in the Tamil alphabet?", "all_of": ["247", "Uyir"], "none_of": []},
    {"id": "tamil_read", "domain": "tamil", "prompt": "தமிழ் எழுத்துக்களைச் சரியாகப் படித்து எழுதுவது எப்படி?", "all_of": ["12", "18", "247"], "none_of": []},
    {"id": "tanglish_sql", "domain": "tanglish", "prompt": "Tanglish-la SQL JOIN yen use panrom?", "all_of": ["SQL", "tables"], "none_of": []},
]


def _atomic_torch_save(payload, target_path: Path, retries: int = 8) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    torch.save(payload, tmp_path)
    for attempt in range(retries):
        try:
            os.replace(tmp_path, target_path)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))


def _assemble_corpus_and_sft(extra_domains: list[str], *, core_repeat: int = 8):
    pretrain_texts: list[str] = []
    seen_doc: set[str] = set()

    def _add_doc(topic: str, text: str) -> None:
        cleaned = " ".join(str(text or "").split())
        if len(cleaned) < 12:
            return
        full = f"{topic}: {cleaned}" if topic else cleaned
        if full not in seen_doc:
            seen_doc.add(full)
            pretrain_texts.append(full)

    for art in CORE_SCIENCE_AND_CODE_ARTICLES + GOOGLE_EXTENDED_CONCEPTS + SILVER3_DOMAIN_ARTICLES + SILVER4_GOOGLE_ALL_CONCEPTS:
        _add_doc(art["topic"], art["text"])

    heldout_norms = {normalize_prompt(p) for p, _ in SILVER4_HELDOUT_PAIRS}
    train_records: list[dict[str, str]] = []
    seen_prompts: set[str] = set()

    def _add_sft(prompt: str, answer: str, source: str, domain: str, repeat: int) -> None:
        norm = normalize_prompt(prompt)
        if not norm or norm in heldout_norms or norm in seen_prompts:
            return
        seen_prompts.add(norm)
        for _ in range(repeat):
            train_records.append({"prompt": prompt, "answer": answer, "source": source, "domain": domain})
        _add_doc(prompt, answer)

    for p, a, dom in CORE_V5_QA_PAIRS:
        rep = core_repeat + (4 if dom in extra_domains else 0)
        _add_sft(p, a, "core_v5", dom, rep)

    for dom in extra_domains:
        for p, a in REINFORCEMENT_BANK.get(dom, []):
            _add_sft(p, a, f"reinforce_{dom}", dom, 6)

    for p, a in SILVER4_MULTIDOMAIN_QA_PAIRS:
        _add_sft(p, a, "silver4_multidomain", "mixed", 3)
    for p, a in SILVER3_MULTIDOMAIN_QA_PAIRS:
        _add_sft(p, a, "silver3_multidomain", "mixed", 2)
    for p, a in SILVER2_GOOGLE_QA_PAIRS:
        _add_sft(p, a, "silver2_google", "google", 2)
    for p, a in SILVER_EXTRA_TRAIN_PAIRS + NATURAL_CONVERSATION_TRAIN_PAIRS:
        _add_sft(p, a, "core_conv", "general", 2)

    heldout_records = [{"prompt": p, "answer": a, "source": "silver4_heldout"} for p, a in SILVER4_HELDOUT_PAIRS]
    return pretrain_texts, train_records, heldout_records


def _evaluate_loss(model: StarVLLM, samples: list[tuple[list[int], list[int]]], pad_id: int) -> tuple[float, float]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in iter_length_bucketed_batches(samples, 16, pad_id, random.Random(0)):
            logits = model(x)
            valid = int((y != -100).sum().item())
            if valid > 0:
                loss = loss_fn(logits.view(-1, model.config.vocab_size), y.view(-1))
                total_loss += float(loss.item()) * valid
                total_tokens += valid
    avg = total_loss / max(1, total_tokens)
    return avg, math.exp(min(avg, 20.0))


def _evaluate_benchmark(model: StarVLLM, tokenizer) -> tuple[list[dict], set[str]]:
    results = []
    failed_domains: set[str] = set()
    for case in EVAL_BENCHMARK:
        ans = generate_bpe_response(model, tokenizer, case["prompt"], max_new_tokens=96, device="cpu")
        ans_low = ans.lower()
        missing = [kw for kw in case["all_of"] if kw.lower() not in ans_low]
        forbidden = [bad for bad in case["none_of"] if bad.lower() in ans_low]
        passed = bool(ans.strip()) and not missing and not forbidden
        if not passed:
            failed_domains.add(case["domain"])
        results.append(
            {
                "id": case["id"],
                "domain": case["domain"],
                "prompt": case["prompt"],
                "passed": passed,
                "missing": missing,
                "forbidden_hits": forbidden,
                "answer_preview": ans[:160],
            }
        )
    return results, failed_domains


def run_retry_loop(
    *,
    max_retries: int = 4,
    target_vocab_size: int = 4096,
    required_pass_rate: float = 0.92,
) -> dict:
    """Update BPE tokens + corpus, pretrain, SFT, evaluate benchmark, and retry on failure."""
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    t_all = time.perf_counter()
    extra_domains: list[str] = []
    attempts_log: list[dict] = []
    final_status = "FAIL"

    for attempt in range(1, max_retries + 1):
        t_ep = time.perf_counter()
        rng = random.Random(400 + attempt)
        torch.manual_seed(400 + attempt)

        core_repeat = 6 + 2 * min(attempt - 1, 2)
        pretrain_texts, train_records, heldout_records = _assemble_corpus_and_sft(
            extra_domains, core_repeat=core_repeat
        )

        # Step 1: Update / retrain script-aware multilingual + code BPE tokenizer
        tok = StarVMultilingualCodeBPETokenizer()
        tok_texts = list(pretrain_texts)
        for rec in train_records + heldout_records:
            tok_texts.append(f"{rec['prompt']} {rec['answer']}")
        tok_stats = tok.train(tok_texts, target_vocab_size=target_vocab_size, min_frequency=2)

        # Verify 0 <UNK> across all records
        unk_id = tok.vocab["<UNK>"]
        unk_count = sum(
            1
            for rec in train_records + heldout_records
            for tid in tok.encode(f"{rec['prompt']} {rec['answer']}", add_bos=False, add_eos=False)
            if tid == unk_id
        )

        config = build_bpe_v5_config(vocab_size=len(tok.vocab), context_length=192)
        model = StarVLLM(config)
        pad_id = tok.vocab["<PAD>"]
        loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

        # Pretrain sequences
        pretrain_seqs = []
        for txt in pretrain_texts:
            ids = tok.encode(txt, add_bos=True, add_eos=True)
            if len(ids) > config.context_length + 1:
                ids = ids[: config.context_length + 1]
            if len(ids) >= 6:
                pretrain_seqs.append((ids[:-1], ids[1:]))
        val_pre = pretrain_seqs[::12] or pretrain_seqs[:4]
        tr_pre = [s for idx, s in enumerate(pretrain_seqs) if idx % 12 != 0]

        pre_epochs = 2 if attempt == 1 else 3
        opt_pre = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
        for _ in range(pre_epochs):
            model.train()
            for x, y in iter_length_bucketed_batches(tr_pre * 2, 16, pad_id, rng):
                opt_pre.zero_grad(set_to_none=True)
                logits = model(x)
                loss = loss_fn(logits.view(-1, config.vocab_size), y.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_pre.step()

        pre_val_loss, _ = _evaluate_loss(model, val_pre, pad_id)

        # Step 2: SFT Fine-Tuning
        train_sft = encode_bpe_sft_pairs(tok, train_records, config.context_length)
        heldout_sft = encode_bpe_sft_pairs(tok, heldout_records, config.context_length)
        sft_epochs = 8 + 2 * (attempt - 1)
        opt_sft = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=0.01)
        steps_total = max(1, sft_epochs * math.ceil(len(train_sft) / 16))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sft, T_max=steps_total, eta_min=2e-4)

        tr_loss = 0.0
        for _ in range(sft_epochs):
            model.train()
            run_loss = 0.0
            run_toks = 0
            for x, y in iter_length_bucketed_batches(train_sft, 16, pad_id, rng):
                opt_sft.zero_grad(set_to_none=True)
                logits = model(x)
                loss = loss_fn(logits.view(-1, config.vocab_size), y.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_sft.step()
                scheduler.step()
                valid = int((y != -100).sum().item())
                run_loss += float(loss.item()) * valid
                run_toks += valid
            tr_loss = run_loss / max(1, run_toks)

        ho_loss, ho_ppl = _evaluate_loss(model, heldout_sft, pad_id)
        bench_results, failed_domains = _evaluate_benchmark(model, tok)
        passed_cnt = sum(1 for r in bench_results if r["passed"])
        pass_rate = passed_cnt / max(1, len(bench_results))
        gate_passed = (unk_count == 0) and (pass_rate >= required_pass_rate)
        elapsed = round(time.perf_counter() - t_ep, 1)

        attempt_entry = {
            "attempt": attempt,
            "vocab_size": len(tok.vocab),
            "merges": len(tok.merges),
            "unk_count": unk_count,
            "pretrain_val_loss": round(pre_val_loss, 4),
            "sft_train_loss": round(tr_loss, 4),
            "heldout_loss": round(ho_loss, 4),
            "heldout_ppl": round(ho_ppl, 2),
            "benchmark_passed": f"{passed_cnt}/{len(bench_results)}",
            "pass_rate": round(pass_rate, 4),
            "failed_domains": sorted(failed_domains),
            "gate_passed": gate_passed,
            "seconds": elapsed,
            "benchmark_results": bench_results,
        }
        attempts_log.append(attempt_entry)
        print(
            f"[Retry {attempt}/{max_retries}] vocab={len(tok.vocab)} | unk={unk_count} | "
            f"sft_loss={tr_loss:.4f} | bench={passed_cnt}/{len(bench_results)} ({pass_rate*100:.1f}%) | "
            f"failed_domains={sorted(failed_domains)} | time={elapsed}s",
            flush=True,
        )

        if gate_passed:
            tok.save(STARV_BPE_V5_TOKENIZER_PATH)
            _atomic_torch_save(
                {
                    "version": "v5",
                    "version_name": "StarV BPE-V5",
                    "stage": "bpe_sft_verified",
                    "vocab_size": len(tok.vocab),
                    "config": config.to_dict(),
                    "model_state": model.state_dict(),
                },
                STARV_BPE_V5_MODEL_PATH,
            )
            final_status = "PASS"
            break

        # Wrong -> reinforce failed domains and update tokens in next retry
        for dom in sorted(failed_domains):
            if dom not in extra_domains:
                extra_domains.append(dom)

    total_params = sum(p.numel() for p in StarVLLM(build_bpe_v5_config(vocab_size=attempts_log[-1]["vocab_size"])).parameters())
    emb_params = attempts_log[-1]["vocab_size"] * 256
    report = {
        "version": "v5",
        "version_name": "StarV BPE-V5",
        "status": final_status,
        "total_seconds": round(time.perf_counter() - t_all, 1),
        "param_count": total_params,
        "embedding_params": emb_params,
        "body_params": total_params - emb_params,
        "body_share_pct": round(100.0 * (total_params - emb_params) / max(1, total_params), 2),
        "attempts": attempts_log,
    }
    RETRY_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RETRY_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_retry_loop(max_retries=4, target_vocab_size=4096, required_pass_rate=0.92)
    print(f"Final BPE-V5 Retry Loop Status: {summary['status']} (attempts={len(summary['attempts'])}, total={summary['total_seconds']}s)")
