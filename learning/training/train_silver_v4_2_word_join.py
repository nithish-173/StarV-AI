"""Train Starv Silver-4 (500K Word-IDs) on Separate Words -> Joined Sentences + SFT."""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.starv_silver_v4_2 import StarVSilver4Config, StarVSilver4LLM
from ai_core.word_id_tokenizer import StarVWordIDTokenizer
from learning.training.build_silver_v4_2_word_join import WORD_JOIN_PRETRAIN_PATH
from learning.training.posttrain_starv_brain import encode_sft_pairs, normalize_prompt
from learning.training.posttrain_starv_silver import SILVER_EXTRA_TRAIN_PAIRS
from learning.training.posttrain_starv_silver2 import SILVER2_GOOGLE_QA_PAIRS
from learning.training.posttrain_starv_silver3 import SILVER3_MULTIDOMAIN_QA_PAIRS
from learning.training.posttrain_starv_silver4 import (
    SILVER4_HELDOUT_PAIRS,
    SILVER4_MULTIDOMAIN_QA_PAIRS,
    _atomic_torch_save,
    _evaluate_sft_chunked,
)
from learning.training.pretrain_starv_brain import iter_length_bucketed_batches
from learning.training.pretrain_starv_silver import build_silver_sequences
from learning.training.pretrain_starv_silver4 import _evaluate_chunked

SILVER4_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_2_tokenizer.json"
SILVER4_FINAL_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_2.pt"
WORD_JOIN_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_silver_v4_2_word_join_report.json"

WORD_JOIN_SFT_PAIRS = [
    (
        "Join separate words into a clear sentence: Gravity pulls objects mass Earth orbit",
        "Gravity is an attractive force between objects with mass that pulls objects toward Earth and keeps planets in orbit.",
    ),
    (
        "Join separate words into a clear sentence: Cloud Run GKE Pub/Sub BigQuery analytics",
        "Cloud Run runs stateless containers, GKE manages clusters, Pub/Sub streams events, and BigQuery runs fast SQL analytics.",
    ),
    (
        "Join separate words into a clear sentence: தமிழ் 12 உயிர் 18 மெய் 247 எழுத்துக்கள்",
        "தமிழ் எழுத்துக்கள் மொத்தம் 247 ஆகும்: 12 உயிரெழுத்துக்கள், 18 மெய்யெழுத்துக்கள், 216 உயிர்மெய் மற்றும் 1 ஆய்த எழுத்து (ஃ).",
    ),
    (
        "Join separate words into a clear sentence: Tanglish SQL JOIN rendu tables common key",
        "SQL JOIN use panni rendu separate tables-la irukkura related rows-ai common key moolam onna serthu read pannalam.",
    ),
    (
        "Write a Python function to add two numbers",
        "Here is the Python function:\n\n```python\ndef add_numbers(a, b):\n    return a + b\n```",
    ),
    (
        "Write a clean Python function to deduplicate preserving order.",
        "Here is the Python function:\n\n```python\ndef dedupe_preserve_order(items):\n    seen = set()\n    return [x for x in items if not (x in seen or seen.add(x))]\n```",
    ),
    (
        "Create a Hello world Java program.",
        'Here is the Java program:\n\n```java\npublic class Main {\n    public static void main(String[] args) {\n        System.out.println("Hello, World!");\n    }\n}\n```',
    ),
    (
        "How do you join separate word tokens into correct answers?",
        "Separate word tokens carry individual Word-IDs that StarV joins using subject-verb-object grammar, connectors, and verified domain facts to form clear answers.",
    ),
]


def main():
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.manual_seed(2042)
    rng = random.Random(2042)

    tokenizer = StarVWordIDTokenizer.load(SILVER4_TOKENIZER_PATH)
    ckpt = torch.load(SILVER4_FINAL_PATH, map_location="cpu", weights_only=True)
    config = StarVSilver4Config(**dict(ckpt["config"]))
    model = StarVSilver4LLM(config)
    model.load_state_dict(ckpt["model_state"], strict=True)
    pad_id = tokenizer.vocab["<PAD>"]

    # Stage 1: Word-Join Corpus Training (Separate Word-IDs -> Joined Sentences)
    train_seqs, val_seqs, n_nat, n_sweep, n_val = build_silver_sequences(
        tokenizer, WORD_JOIN_PRETRAIN_PATH, config.context_length
    )
    batch_size = 16
    grad_accum = 2
    chunk_tokens = 64

    t0 = time.perf_counter()
    start_val, start_ppl = _evaluate_chunked(
        model, val_seqs, pad_id, batch_size=batch_size, chunk_tokens=chunk_tokens
    )
    print(
        f"Starv Silver-4 Word-Join Training | train_seqs={len(train_seqs)} (nat={n_nat}, sweep={n_sweep}) "
        f"| val={n_val} | start_val_loss={start_val:.4f} (ppl={start_ppl:.2f})",
        flush=True,
    )

    batches_pre = max(1, math.ceil(len(train_seqs) / batch_size))
    opt_pre = torch.optim.AdamW(model.parameters(), lr=9.0e-4, weight_decay=0.01)
    model.train()
    opt_pre.zero_grad(set_to_none=True)
    pre_loss_sum = 0.0
    pre_toks = 0
    for b_idx, (x, y) in enumerate(iter_length_bucketed_batches(train_seqs, batch_size, pad_id, rng), 1):
        loss_t, valid = model.chunked_cross_entropy_loss(x, y, ignore_index=-100, chunk_tokens=chunk_tokens)
        if valid <= 0:
            continue
        (loss_t / float(grad_accum)).backward()
        pre_loss_sum += float(loss_t.item()) * valid
        pre_toks += valid
        if (b_idx % grad_accum == 0) or (b_idx == batches_pre):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_pre.step()
            opt_pre.zero_grad(set_to_none=True)
        if b_idx % 150 == 0 or b_idx == batches_pre:
            print(
                f"  [word-join pretrain] batch {b_idx}/{batches_pre} | avg_loss={pre_loss_sum / max(1, pre_toks):.4f} "
                f"| elapsed={time.perf_counter() - t0:.0f}s",
                flush=True,
            )

    end_pre_val, end_pre_ppl = _evaluate_chunked(
        model, val_seqs, pad_id, batch_size=batch_size, chunk_tokens=chunk_tokens
    )

    # Stage 2: Question-Understanding + Word-Joining + Separate CodeBox SFT
    heldout_norms = {normalize_prompt(p) for p, _ in SILVER4_HELDOUT_PAIRS}
    heldout_records = [{"prompt": p, "answer": a, "source": "silver4_heldout"} for p, a in SILVER4_HELDOUT_PAIRS]
    train_records = []
    seen_p = set()

    def _add(p, a, src, repeat=1):
        norm = normalize_prompt(p)
        if not norm or norm in heldout_norms or norm in seen_p:
            return
        seen_p.add(norm)
        for _ in range(repeat):
            train_records.append({"prompt": p, "answer": a, "source": src})

    for p, a in WORD_JOIN_SFT_PAIRS:
        _add(p, a, "word_join_sft", repeat=6)
    for p, a in SILVER4_MULTIDOMAIN_QA_PAIRS:
        _add(p, a, "silver4_multidomain_qa", repeat=4)
    for p, a in SILVER3_MULTIDOMAIN_QA_PAIRS + SILVER2_GOOGLE_QA_PAIRS + SILVER_EXTRA_TRAIN_PAIRS:
        _add(p, a, "multidomain_core", repeat=2)

    unk_id = tokenizer.vocab["<UNK>"]
    sft_unk = sum(
        1
        for rec in train_records + heldout_records
        for tid in tokenizer.encode(f"{rec['prompt']} {rec['answer']}", add_bos=False, add_eos=False)
        if tid == unk_id
    )
    train_samples = encode_sft_pairs(tokenizer, train_records, config.context_length)
    heldout_samples = encode_sft_pairs(tokenizer, heldout_records, config.context_length)

    opt_sft = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.01)
    sft_epochs = 3
    sft_history = []
    for ep in range(1, sft_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        opt_sft.zero_grad(set_to_none=True)
        run_loss = 0.0
        run_toks = 0
        sft_batches = max(1, math.ceil(len(train_samples) / batch_size))
        for b_idx, (x, y) in enumerate(iter_length_bucketed_batches(train_samples, batch_size, pad_id, rng), 1):
            loss_t, valid = model.chunked_cross_entropy_loss(x, y, ignore_index=-100, chunk_tokens=chunk_tokens)
            if valid <= 0:
                continue
            (loss_t / float(grad_accum)).backward()
            run_loss += float(loss_t.item()) * valid
            run_toks += valid
            if (b_idx % grad_accum == 0) or (b_idx == sft_batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_sft.step()
                opt_sft.zero_grad(set_to_none=True)
        tr_loss = run_loss / max(1, run_toks)
        ho_loss, ho_ppl = _evaluate_sft_chunked(
            model, heldout_samples, pad_id, batch_size=batch_size, chunk_tokens=chunk_tokens
        )
        sft_history.append({
            "epoch": ep,
            "train_loss": round(tr_loss, 4),
            "heldout_loss": round(ho_loss, 4),
            "heldout_ppl": round(ho_ppl, 2),
            "seconds": round(time.perf_counter() - ep_t0, 1),
        })
        print(
            f"  [word-join SFT] Epoch {ep}/{sft_epochs} | train_loss={tr_loss:.4f} | heldout_loss={ho_loss:.4f}",
            flush=True,
        )

    _atomic_torch_save(
        {
            "version": "v4.2",
            "version_name": "Starv Silver-4",
            "stage": "posttrained_500k_word_join_codebox",
            "vocab_size": config.vocab_size,
            "config": config.to_dict(),
            "model_state": model.state_dict(),
        },
        SILVER4_FINAL_PATH,
    )

    total_sec = round(time.perf_counter() - t0, 1)
    report = {
        "version": "v4.2",
        "version_name": "Starv Silver-4",
        "stage": "separate_words_to_joined_sentences",
        "vocab_size": config.vocab_size,
        "pretrain_sequences": len(train_seqs),
        "start_val_loss": round(start_val, 4),
        "end_val_loss": round(end_pre_val, 4),
        "end_val_ppl": round(end_pre_ppl, 2),
        "sft_samples": len(train_samples),
        "sft_unk_count": sft_unk,
        "sft_history": sft_history,
        "total_seconds": total_sec,
    }
    WORD_JOIN_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Starv Silver-4 Word-Join checkpoint -> {SILVER4_FINAL_PATH} in {total_sec}s", flush=True)


if __name__ == "__main__":
    main()
