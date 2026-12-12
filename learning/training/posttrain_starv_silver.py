import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.starv_silver_v3 import StarVSilverConfig, StarVSilverLLM
from ai_core.word_id_tokenizer import StarVWordIDTokenizer
from learning.training.posttrain_starv_brain import (
    NATURAL_CONVERSATION_TRAIN_PAIRS,
    encode_sft_pairs,
    evaluate_sft_loss,
    normalize_prompt,
)
from learning.training.pretrain_starv_brain import iter_length_bucketed_batches

SILVER_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v3_tokenizer.json"
SILVER_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v3_pretrained.pt"
SILVER_FINAL_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v3.pt"
SILVER_CONV_TRAIN_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v3_conv_train.jsonl"
SILVER_HELDOUT_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v3_heldout.jsonl"
SILVER_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_silver_v3_report.json"

# Version 3 ('Starv Silver') training pairs emphasizing word connection, multi-sentence
# paragraph construction across domains, user-question comprehension, and natural dialogue.
SILVER_EXTRA_TRAIN_PAIRS = [
    ("Which model version are you?", "I am Starv Silver, Version 3 of StarV, trained with 100,000 word IDs for natural conversation and clear cross-domain answers."),
    ("What can Starv Silver do well?", "Starv Silver connects everyday and technical words into clear sentences and paragraphs, answers user questions across domains, and handles multi-turn dialogue."),
    ("Connect algorithm, reliability, and documentation into one clear sentence.", "Clear documentation explains how an algorithm works so teams can maintain software with steady reliability."),
    ("Write a short paragraph connecting focus, hydration, and rest for studying.", "Effective studying depends on protecting quiet focus blocks rather than multitasking. Steady hydration keeps mental energy sharp, while getting proper night rest helps your memory keep what you studied."),
    ("Connect Cache-Control, ETag, and latency into a helpful paragraph.", "Smart web caching pairs Cache-Control rules with ETag checks to lower network latency. When cached data stays fresh, users get quick responses and servers handle far fewer repeat downloads."),
    ("Connect passkeys, biometrics, and phishing into one meaningful explanation.", "Passkeys pair device biometrics with cryptographic domain checks so fake phishing sites cannot capture or reuse your login."),
    ("How do I write a strong paragraph from separate facts?", "Start with one clear topic sentence, connect supporting facts with words like because or therefore, and close with a short practical takeaway."),
    ("Why is connecting words properly important in conversation?", "Proper transitions show cause, contrast, and sequence, helping the listener understand not only separate facts but how ideas fit together."),
    ("Explain budgeting and emergency savings simply.", "Good budgeting tracks income against fixed needs first, while emergency savings set aside accessible cash for unexpected bills or repairs."),
    ("How do you balance speed and safety when building software?", "Write modular code with clear verification tests early so changes move quickly without breaking existing behavior."),
    ("What is the difference between a sentence and a paragraph?", "A sentence expresses one complete thought, while a paragraph connects several related sentences around one shared topic."),
    ("Summarize healthy daily habits in two clear sentences.", "Consistent wake times, balanced meals, regular movement, and steady hydration keep daily energy predictable. Setting clear priorities each evening reduces morning stress and improves focus."),
    ("How does StarV decide what a user question really means?", "It reads the full question, checks any earlier conversation context, identifies the goal such as explaining or comparing, and builds a direct grammatical answer."),
    (
        "[Previous context] User: What is the difference between a sentence and a paragraph? AI: A sentence shares one thought while a paragraph links related sentences around one topic. [End context] User question: Give a quick tip for linking those sentences smoothly.",
        "Repeat key topic nouns carefully and use natural bridges such as because, however, or meanwhile so each sentence builds on the one before it.",
    ),
    (
        "[Previous context] User: Why combine Cache-Control with ETag checks? AI: Together they reuse unchanged responses and cut latency. [End context] User question: Which status code says the cached copy is still good?",
        "HTTP 304 Not Modified tells the browser its saved copy is still valid so the body does not need to be sent again.",
    ),
]

# Strictly disjoint Version 3 ('Starv Silver') held-out prompts (0 overlap with training).
SILVER_HELDOUT_PAIRS = [
    ("Hi, can you help me out today?", "Hi! Of course, let me know what you would like to work on today."),
    ("Thanks a lot for explaining everything clearly.", "You're very welcome! I'm always glad to help break things down simply."),
    ("What makes Starv Silver different as Version 3?", "Starv Silver expands the word vocabulary to 100,000 IDs and trains connected sentence construction alongside cross-domain question answering."),
    ("Connect encryption, backups, and reliability into one clear sentence.", "Regular backups paired with strong encryption protect sensitive records while keeping recovery systems ready for reliability."),
    ("Write a short two-sentence paragraph about planning tasks and avoiding stress.", "Breaking work into small realistic milestones removes the guesswork of where to begin. Focusing on one priority at a time helps you finish calmly without rushing."),
    ("Explain why ETag conditional requests are helpful.", "Conditional requests let the server send 304 Not Modified when content is unchanged, saving bandwidth and loading pages faster."),
    ("How do passkeys protect against phishing websites?", "Passkeys verify the genuine site domain cryptographically with local biometrics or a PIN, so spoofed pages fail."),
    ("What is the purpose of ViewModel in an Android screen?", "ViewModel keeps UI state intact during configuration changes like rotating the phone."),
    ("In plain terms, what is post-training fine-tuning?", "Post-training teaches a pre-trained language model how to respond naturally, politely, and directly in conversation."),
    ("How should I schedule deep focus time on my calendar?", "Reserve dedicated focus blocks apart from meetings, use distinct colors, and keep reminders brief."),
    (
        "[Previous context] User: Passkeys use local biometrics locked to real site domains. [End context] User question: Why is that better than a reused password?",
        "Because even if someone builds a fake login page, a passkey will not authenticate on the wrong domain.",
    ),
    (
        "[Previous context] User: Self-supervised pre-training learns grammar and knowledge from prose. [End context] User question: What step turns that into a chatbot?",
        "Supervised conversation post-training aligns the pre-trained model to answer user prompts directly and helpfully.",
    ),
]


def build_silver_conv_datasets():
    heldout_records = []
    heldout_norms = set()
    for p, a in SILVER_HELDOUT_PAIRS:
        heldout_norms.add(normalize_prompt(p))
        heldout_records.append({"prompt": p, "answer": a, "source": "silver_heldout"})

    train_records = []
    seen_train = set()

    def _add(p, a, src, repeat=1):
        norm = normalize_prompt(p)
        if not norm or norm in heldout_norms:
            return
        if norm in seen_train and repeat == 1:
            return
        seen_train.add(norm)
        for _ in range(repeat):
            train_records.append({"prompt": p, "answer": a, "source": src})

    for p, a in SILVER_EXTRA_TRAIN_PAIRS:
        _add(p, a, "silver_core", repeat=6)

    for p, a in NATURAL_CONVERSATION_TRAIN_PAIRS:
        _add(p, a, "natural_conv_core", repeat=5)

    # Add clean human Q&As from existing StarV corpus across all domains (skipping synthetic card templates)
    v2_corpus = PROJECT_ROOT / "learning" / "dataset" / "starv_llm_v2_corpus.jsonl"
    if v2_corpus.exists():
        extras = []
        with v2_corpus.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("source") not in ("v1_base_corpus", "v2_review_cards"):
                    continue
                prompt = str(rec.get("prompt", "")).strip()
                answer = str(rec.get("answer", "")).strip()
                if not prompt or not answer or len(answer.split()) > 42:
                    continue
                if any(
                    prefix in answer
                    for prefix in ("In brief,", "Simply put,", "In simple terms,", "Think of ")
                ):
                    continue
                extras.append((prompt, answer, f"v2:{rec.get('domain', 'general')}"))
        rng_extra = random.Random(42)
        rng_extra.shuffle(extras)
        for p, a, src in extras[:90]:
            _add(p, a, src, repeat=1)

    SILVER_CONV_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SILVER_CONV_TRAIN_PATH.open("w", encoding="utf-8") as f_tr:
        for r in train_records:
            f_tr.write(json.dumps(r, ensure_ascii=False) + "\n")
    with SILVER_HELDOUT_PATH.open("w", encoding="utf-8") as f_ho:
        for r in heldout_records:
            f_ho.write(json.dumps(r, ensure_ascii=False) + "\n")

    return train_records, heldout_records


def main():
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.manual_seed(2026)
    rng = random.Random(2026)

    tokenizer = StarVWordIDTokenizer.load(SILVER_TOKENIZER_PATH)
    ckpt = torch.load(SILVER_PRETRAINED_PATH, map_location="cpu", weights_only=True)
    cfg_dict = dict(ckpt["config"])
    config = StarVSilverConfig(**cfg_dict)
    model = StarVSilverLLM(config)
    model.load_state_dict(ckpt["model_state"])

    train_records, heldout_records = build_silver_conv_datasets()
    train_norm = {normalize_prompt(r["prompt"]) for r in train_records}
    heldout_norm = {normalize_prompt(r["prompt"]) for r in heldout_records}
    overlap = train_norm & heldout_norm
    if overlap:
        raise RuntimeError(f"Detected held-out prompt leakage: {overlap}")

    unk_id = tokenizer.vocab["<UNK>"]
    total_tok = 0
    unk_tok = 0
    for rec in train_records + heldout_records:
        for tid in tokenizer.encode(f"{rec['prompt']} {rec['answer']}", add_bos=False, add_eos=False):
            total_tok += 1
            if tid == unk_id:
                unk_tok += 1

    train_samples = encode_sft_pairs(tokenizer, train_records, config.context_length)
    heldout_samples = encode_sft_pairs(tokenizer, heldout_records, config.context_length)
    pad_id = tokenizer.vocab["<PAD>"]

    init_ho_loss, init_ho_ppl = evaluate_sft_loss(model, heldout_samples, pad_id, config.vocab_size)
    print(
        f"Starv Silver (V3) Post-training | train_samples={len(train_samples)} | heldout_samples={len(heldout_samples)} "
        f"| prompt_overlap=0 | conv_unk={unk_tok}/{total_tok} | pretrained_heldout_loss={init_ho_loss:.4f} (ppl={init_ho_ppl:.2f})"
    )

    epochs = 20
    batch_size = 24
    lr = 2.8e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.015)
    steps_per_epoch = max(1, math.ceil(len(train_samples) / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(8, int(0.06 * total_steps))

    def _lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.20, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.05)

    best_ho_loss = float("inf")
    best_ho_epoch = 0
    best_score = float("inf")
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_tokens = 0

        for x, y in iter_length_bucketed_batches(train_samples, batch_size, pad_id, rng):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits.view(-1, config.vocab_size), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            valid = int((y != -100).sum().item())
            running_loss += float(loss.item()) * valid
            running_tokens += valid

        train_loss = running_loss / max(1, running_tokens)
        train_ppl = math.exp(min(20.0, train_loss))
        ho_loss, ho_ppl = evaluate_sft_loss(model, heldout_samples, pad_id, config.vocab_size)
        ep_sec = time.perf_counter() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_ppl": round(train_ppl, 2),
                "heldout_loss": round(ho_loss, 4),
                "heldout_ppl": round(ho_ppl, 2),
                "seconds": round(ep_sec, 1),
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} (ppl={train_ppl:.2f}) "
            f"| heldout_loss={ho_loss:.4f} (ppl={ho_ppl:.2f}) | {ep_sec:.1f}s"
        )

        if ho_loss < best_ho_loss:
            best_ho_loss = ho_loss
            best_ho_epoch = epoch

        score = 0.35 * ho_loss + 0.65 * train_loss
        if epoch >= 10 and score < best_score:
            best_score = score
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config.to_dict(),
                    "version": "v3",
                    "version_name": "Starv Silver",
                    "stage": "posttrain_natural_conversation_qa",
                    "vocab_size": config.vocab_size,
                    "tokenizer_path": "ai_core/starv_silver_v3_tokenizer.json",
                    "pretrained_from": "ai_core/starv_silver_v3_pretrained.pt",
                    "posttrain_metrics": {
                        "selected_epoch": epoch,
                        "best_heldout_epoch": best_ho_epoch,
                        "pretrained_heldout_loss": round(init_ho_loss, 4),
                        "best_heldout_loss": round(best_ho_loss, 4),
                        "selected_heldout_loss": round(ho_loss, 4),
                        "selected_heldout_ppl": round(ho_ppl, 2),
                        "final_train_loss": round(train_loss, 4),
                    },
                },
                SILVER_FINAL_PATH,
            )

    best_ckpt = torch.load(SILVER_FINAL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state"])
    model.eval()

    probe_prompts = [
        "Hello!",
        "Which model version are you?",
        "Connect algorithm, reliability, and documentation into one clear sentence.",
        "Explain HTTP Cache-Control simply.",
        "Hi, can you help me out today?",  # held-out
        "What makes Starv Silver different as Version 3?",  # held-out
        "Connect encryption, backups, and reliability into one clear sentence.",  # held-out
    ]
    sample_outputs = []
    for p in probe_prompts:
        out = model.generate_text(tokenizer, p, max_new_tokens=55, temperature=0.0, repetition_penalty=1.22)
        sample_outputs.append({"prompt": p, "response": out})
        print(f"[Sample] Q: {p!r}\n         A: {out!r}")

    total_sec = time.perf_counter() - t_start
    report = {
        "version": "v3",
        "version_name": "Starv Silver",
        "stage": "posttrain_natural_conversation_qa",
        "model_path": str(SILVER_FINAL_PATH.relative_to(PROJECT_ROOT)),
        "pretrained_path": str(SILVER_PRETRAINED_PATH.relative_to(PROJECT_ROOT)),
        "tokenizer_path": str(SILVER_TOKENIZER_PATH.relative_to(PROJECT_ROOT)),
        "config": config.to_dict(),
        "train_samples": len(train_samples),
        "heldout_samples": len(heldout_samples),
        "prompt_overlap": len(overlap),
        "conv_unk_tokens": f"{unk_tok}/{total_tok}",
        "pretrained_heldout_loss": round(init_ho_loss, 4),
        "pretrained_heldout_ppl": round(init_ho_ppl, 2),
        "best_heldout_loss": round(best_ho_loss, 4),
        "total_seconds": round(total_sec, 1),
        "history": history,
        "sample_outputs": sample_outputs,
    }
    SILVER_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Starv Silver post-training completed in {total_sec:.1f}s -> saved {SILVER_FINAL_PATH}")


if __name__ == "__main__":
    main()
