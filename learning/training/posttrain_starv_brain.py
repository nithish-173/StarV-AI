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

from ai_core.starv_brain_52k import StarVBrainConfig, StarVBrainLLM
from ai_core.word_id_tokenizer import StarVWordIDTokenizer
from learning.training.pretrain_starv_brain import iter_length_bucketed_batches

TOKENIZER_52K_PATH = PROJECT_ROOT / "ai_core" / "starv_brain_52k_tokenizer.json"
PRETRAINED_MODEL_PATH = PROJECT_ROOT / "ai_core" / "starv_brain_52k_pretrained.pt"
FINAL_BRAIN_MODEL_PATH = PROJECT_ROOT / "ai_core" / "starv_brain_52k.pt"
CONV_TRAIN_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_brain_conv_train.jsonl"
CONV_HELDOUT_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_brain_conv_heldout.jsonl"
POSTTRAIN_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_brain_52k_report.json"

# Dedicated natural conversation training pairs (everyday dialogue + follow-ups +
# conversational Google/computing explanations) kept separate from held-out prompts.
NATURAL_CONVERSATION_TRAIN_PAIRS = [
    ("Hello!", "Hello! Great to talk with you. How can I help you today?"),
    ("Hi!", "Hi there! How is your day going so far?"),
    ("Hi there!", "Hi! How is your day going so far? Let me know what you need."),
    ("Hey!", "Hey! Good to hear from you. What would you like to talk about?"),
    ("Hey, how are you doing?", "I'm doing well, thank you for asking! How can I assist you today?"),
    ("How are you today?", "I'm doing great and ready to help. What's on your mind today?"),
    ("Good morning!", "Good morning! Hope you have a calm and productive day ahead."),
    ("Good afternoon!", "Good afternoon! What are we working on right now?"),
    ("Good evening!", "Good evening! Feel free to ask anything before wrapping up your day."),
    ("Who are you?", "I'm StarV, your local assistant. I can chat naturally and help explain technical or everyday topics clearly."),
    ("What can you help me with?", "I can chat with you, explain web and AI concepts simply, and help organize study or work plans."),
    ("Thank you so much!", "You're very welcome! Reach out anytime you need another hand."),
    ("Thanks a lot!", "Glad to help! Let me know if anything else comes up."),
    ("Thanks, that really helped.", "I'm glad that helped! Let me know if you want to explore the next step."),
    ("Nice to meet you!", "Nice to meet you too! I'm ready whenever you want to chat or solve a problem."),
    ("See you later!", "See you later! Have a wonderful rest of your day."),
    ("Goodbye for now.", "Goodbye! Take care, and come back whenever you want to continue."),
    ("Can you help me with something quick?", "Of course! Tell me what you need and we'll take it one step at a time."),
    ("I feel overwhelmed with my tasks today.", "Take a slow breath first. Pick just one small task you can finish in ten minutes to build momentum."),
    ("I have too much on my plate right now.", "Let's simplify it: write down the top three tasks that actually matter today and pause the rest."),
    ("How can I stay focused while studying?", "Try silencing phone alerts, setting a clear twenty-five minute focus timer, and working on one single topic at a time."),
    ("Any tips for remembering what I read?", "Pause after each page and summarize the main idea out loud in your own simple words."),
    ("Give me a quick study tip.", "After reading a section, close your notes and explain the main idea out loud in plain simple words."),
    ("I did not sleep well last night.", "Keep today's plan light, drink plenty of water, get some natural light early, and aim for an earlier bedtime tonight."),
    ("How do I stop procrastinating on a hard task?", "Lower the starting bar: tell yourself you only need to work on the very first piece for five minutes."),
    ("How should I start a big project?", "Break the big project into small clear milestones, then finish the smallest working piece before polishing details."),
    ("What makes a good daily routine?", "A steady wake time, short focused work blocks, movement breaks, and a realistic list of three main priorities."),
    ("How can I make better use of my morning?", "Decide your top priority the night before so you can start calmly without wasting energy deciding what comes first."),
    ("How can I improve my writing?", "Use short clear sentences, keep one main idea per paragraph, and cut unnecessary filler words."),
    ("How do I explain technical ideas clearly?", "Start with what problem it solves in everyday life before introducing technical names or details."),
    ("What is a computer algorithm?", "An algorithm is simply a clear, step-by-step recipe for solving a problem or finishing a calculation."),
    ("What is RAM in a computer?", "RAM is fast temporary working memory that holds active programs and data while your computer is running."),
    ("How is RAM different from storage?", "RAM clears out when power turns off and holds active work, while SSD or hard drive storage keeps files long term."),
    ("Explain self-attention in simple words.", "Self-attention lets each word look at other words in the same sentence so the model understands context and references together."),
    ("What is a Transformer model?", "A Transformer is a neural network that uses parallel self-attention layers instead of slow step-by-step loops to read and generate language."),
    ("Why was multi-head attention introduced?", "Running several attention heads in parallel lets the model notice grammar, word meaning, and long-range links at the same time."),
    ("What does a language model embedding do?", "An embedding turns each word ID into a list of numbers so words with related meanings sit near each other."),
    ("How does tokenization work in plain English?", "Tokenization splits sentences into words or smaller pieces and maps each piece to a unique integer ID the model can look up."),
    ("What is the difference between a word tokenizer and subword tokenization?", "A word tokenizer assigns one integer ID to each full word, while subword methods break rarer words into smaller pieces."),
    ("Why do language models use both pre-training and post-training?", "Pre-training builds broad language and world knowledge from large text collections, while post-training tunes the model to answer questions helpfully in natural conversation."),
    ("What happens during pre-training?", "During pre-training, the model practices predicting the next word across lots of prose so it learns grammar, facts, and structure."),
    ("What is Retrieval-Augmented Generation used for?", "RAG looks up current or private documents at question time so the model answers from real context rather than guessing from memory."),
    ("Explain HTTP Cache-Control simply.", "Cache-Control tells browsers and proxies how long they can safely reuse a downloaded response instead of asking the server again."),
    ("Why is HTTP caching helpful for websites?", "Caching reuses saved images, scripts, and data locally so pages load faster and servers do less repeated work."),
    ("How does ETag caching save bandwidth?", "The browser sends its saved ETag with If-None-Match, and if nothing changed, the server replies 304 Not Modified without resending the whole file."),
    ("What does HTTP 304 Not Modified mean?", "It means the saved copy in the browser is still fresh, so the server does not need to send the file again."),
    ("What is the difference between no-cache and no-store?", "No-cache allows storing a copy only if revalidated with the server each time, while no-store forbids saving the response anywhere."),
    ("What does a Service Worker do offline?", "A Service Worker sits between the browser and the network so cached pages can load fast or even work offline."),
    ("When should I use CSS Flexbox vs CSS Grid?", "Use Flexbox when arranging items in one row or column, and use CSS Grid when lining up both rows and columns together."),
    ("Why should images declare width and height in HTML?", "Giving explicit width and height reserves space while loading so the page does not jump around unexpectedly."),
    ("Why are semantic HTML tags useful?", "Tags like header, nav, main, and footer tell both browsers and screen readers what each section of the page is for."),
    ("How do container queries improve CSS components?", "Container queries let a card or widget adapt to its parent container width instead of only the full browser window."),
    ("What makes a website easier to use with a keyboard?", "Clear focus rings, logical tab order, and proper buttons let keyboard users navigate smoothly without a mouse."),
    ("What are passkeys and why are they safer?", "Passkeys use device biometrics or a PIN paired with cryptographic keys bound to the real site domain, so fake sites cannot steal them."),
    ("Why should people stop reusing passwords?", "If one website leaks a reused password, attackers can immediately try that same login on other important accounts."),
    ("Is an authenticator app safer than SMS codes?", "Yes. Authenticator apps and hardware security keys avoid phone number risks like SIM swapping."),
    ("Why should I keep recovery contacts up to date?", "Verified recovery emails and phone numbers help you safely recover access if you ever lose your primary device."),
    ("What does ViewModel do in Android?", "ViewModel holds screen UI state across lifecycle events like screen rotation so user data is not lost."),
    ("What is Jetpack Compose in Android?", "Jetpack Compose is the modern declarative UI toolkit for Android for building screens directly in Kotlin code."),
    ("What is AndroidManifest used for?", "It declares app components, permissions, and entry points so the Android system knows how to run the software."),
    ("What is the difference between explicit and implicit intents?", "Explicit intents open a specific screen you name directly, while implicit intents ask Android to pick an app that handles an action."),
    ("What is adb used for in Android development?", "Android Debug Bridge (adb) connects your computer to an Android device over USB or Wi-Fi so you can install apps and run diagnostics."),
    ("How can I organize my day with Google Calendar?", "Block dedicated focus hours on your calendar, color-code deep work apart from meetings, and set brief five to ten minute reminders."),
    ("Why share a Google Drive link instead of email attachments?", "Sharing one link keeps everyone editing the single latest document without creating conflicting file copies."),
    ("How do Google Docs and Tasks work together for teams?", "Teams can draft emails collaboratively in Docs or turn action items straight into tracked Tasks with due dates."),
    ("What does 24/7 carbon-free energy mean?", "It means matching every hour of data center electricity demand with clean energy sources like solar, wind, hydro, or geothermal on the local grid."),
    ("Why does cooling water matter for cloud data centers?", "Responsible cooling uses air or recycled water so compute growth does not strain local fresh water supplies."),
    (
        "[Previous context] User: How does HTTP Cache-Control work? AI: Cache-Control tells browsers how long to reuse responses safely. [End context] User question: Explain that with an everyday example.",
        "Think of it like keeping a menu card on your fridge: if nothing changed this week, you read your saved copy instead of walking back to the restaurant.",
    ),
    (
        "[Previous context] User: What are passkeys? AI: Passkeys verify identity using device biometrics or PINs bound to the genuine site. [End context] User question: Summarize that in one short line.",
        "Passkeys replace fragile passwords with domain-locked device sign-in that phishing pages cannot copy.",
    ),
    (
        "[Previous context] User: How does self-attention work? AI: Self-attention lets tokens compare context across a sequence in parallel. [End context] User question: Why does that help conversation?",
        "Because the model can connect pronouns or follow-up questions back to what you mentioned several turns earlier.",
    ),
    (
        "[Previous context] User: Why combine pre-training and post-training? AI: Pre-training teaches general patterns while post-training shapes helpful dialogue. [End context] User question: What happens if you skip post-training?",
        "Without post-training, the model might just keep rambling like a document instead of answering your question directly.",
    ),
    (
        "[Previous context] User: How do Flexbox and CSS Grid differ? AI: Flexbox works along one axis while Grid handles rows and columns together. [End context] User question: Which should I pick for a navigation bar?",
        "Pick Flexbox for a single-row navigation bar, since items mostly align along one horizontal line.",
    ),
    (
        "[Previous context] User: Why use ViewModel in Android? AI: ViewModel preserves screen state across rotation. [End context] User question: Explain that more simply.",
        "It keeps your screen data safe when the phone rotates sideways instead of starting the form all over again.",
    ),
    ("Can you talk clearly and concisely?", "Of course! I will keep answers clear, friendly, and straight to the point."),
    ("What if I ask something unclear?", "I will let you know what part seems ambiguous and offer a clear interpretation or ask a quick follow-up question."),
    ("How do you handle topics you do not know?", "It is always better to be honest about limits or gaps than to guess facts."),
    ("Give me three tips for calm communication.", "Listen carefully first, state your main point clearly in plain words, and check that the other person has room to respond."),
]

# Strictly held-out natural conversation prompts (0 prompt overlap with training).
NATURAL_CONVERSATION_HELDOUT_PAIRS = [
    ("Hi, can you help me out today?", "Hi! Of course, let me know what you would like to work on today."),
    ("How's everything going?", "Things are going well! What would you like to talk about or solve today?"),
    ("Thanks a lot for explaining everything clearly.", "You're very welcome! I'm always glad to help break things down simply."),
    ("I feel tired and behind on my work.", "Start small: choose one simple item you can complete in ten minutes, then take a brief water break."),
    ("What is a simple way to manage focus blocks?", "Pick one clear task, silence notifications for twenty-five minutes, and review your progress when the timer ends."),
    ("Explain why ETag conditional requests are helpful.", "Conditional requests let the server send 304 Not Modified when content is unchanged, saving bandwidth and loading pages faster."),
    ("Why does CSS Grid help responsive layouts?", "CSS Grid organizes two-dimensional rows and columns cleanly so elements adapt smoothly across screen sizes."),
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


def normalize_prompt(text):
    return " ".join(str(text or "").strip().lower().split())


def build_conversation_datasets():
    """Assemble train & held-out conversation pairs with verified zero prompt overlap."""
    heldout_records = []
    heldout_prompts_norm = set()
    for prompt, answer in NATURAL_CONVERSATION_HELDOUT_PAIRS:
        norm = normalize_prompt(prompt)
        heldout_prompts_norm.add(norm)
        heldout_records.append({"prompt": prompt, "answer": answer, "source": "heldout_natural_conv"})

    train_records = []
    seen_train_prompts = set()

    def _add_train(prompt, answer, source, repeat=1):
        norm = normalize_prompt(prompt)
        if not norm or norm in heldout_prompts_norm:
            return
        if norm in seen_train_prompts and repeat == 1:
            return
        seen_train_prompts.add(norm)
        for _ in range(repeat):
            train_records.append({"prompt": prompt, "answer": answer, "source": source})

    # Weight core natural conversation pairs cleanly and add clean human-phrased V1/V2 Q&As
    # (skipping synthetic card templates so greetings and dialogue stay completely natural).
    for prompt, answer in NATURAL_CONVERSATION_TRAIN_PAIRS:
        _add_train(prompt, answer, "natural_conv_core", repeat=5)

    # Include non-template StarV Q&A pairs
    v2_train = PROJECT_ROOT / "learning" / "dataset" / "starv_llm_v2_corpus.jsonl"
    if v2_train.exists():
        rng_strat = random.Random(42)
        clean_extras = []
        with v2_train.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("source") not in ("v1_base_corpus", "v2_review_cards"):
                    continue
                prompt = str(rec.get("prompt", "")).strip()
                answer = str(rec.get("answer", "")).strip()
                if not prompt or not answer or len(answer.split()) > 38:
                    continue
                if any(
                    phrase in answer
                    for phrase in ("In brief,", "Simply put,", "In simple terms,", "Think of ")
                ):
                    continue
                clean_extras.append((prompt, answer, f"v2:{rec.get('domain', 'general')}"))
        rng_strat.shuffle(clean_extras)
        for prompt, answer, src in clean_extras[:75]:
            _add_train(prompt, answer, src, repeat=1)

    CONV_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CONV_TRAIN_PATH.open("w", encoding="utf-8") as f_tr:
        for r in train_records:
            f_tr.write(json.dumps(r, ensure_ascii=False) + "\n")
    with CONV_HELDOUT_PATH.open("w", encoding="utf-8") as f_ho:
        for r in heldout_records:
            f_ho.write(json.dumps(r, ensure_ascii=False) + "\n")

    return train_records, heldout_records


def encode_sft_pairs(tokenizer, records, max_ctx: int):
    """
    Create prompt-masked supervised fine-tuning (input, target) sequences where
    loss is computed only on assistant answer tokens + <EOS>.
    """
    assistant_id = tokenizer.vocab["<ASSISTANT>"]
    eos_id = tokenizer.vocab["<EOS>"]
    samples = []

    for rec in records:
        formatted = tokenizer.format_chat(rec["prompt"], rec["answer"])
        ids = tokenizer.encode(formatted, add_bos=True, add_eos=True)
        if len(ids) > max_ctx + 1:
            ids = ids[: max_ctx + 1]
        if assistant_id not in ids:
            continue
        asst_pos = ids.index(assistant_id)
        if len(ids) <= asst_pos + 2:
            continue

        inp = ids[:-1]
        tgt = list(ids[1:])
        # Mask everything before the first token AFTER <ASSISTANT>
        for i in range(min(asst_pos, len(tgt))):
            tgt[i] = -100
        if eos_id not in tgt:
            tgt[-1] = eos_id
        samples.append((inp, tgt))
    return samples


@torch.no_grad()
def evaluate_sft_loss(model, samples, pad_id, vocab_size, batch_size=32):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    total_loss = 0.0
    total_tokens = 0
    rng = random.Random(0)
    for x, y in iter_length_bucketed_batches(samples, batch_size, pad_id, rng):
        logits = model(x)
        valid = int((y != -100).sum().item())
        if valid == 0:
            continue
        loss = loss_fn(logits.view(-1, vocab_size), y.view(-1))
        total_loss += float(loss.item()) * valid
        total_tokens += valid
    avg_loss = total_loss / max(1, total_tokens)
    return avg_loss, math.exp(min(20.0, avg_loss))


def main():
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.manual_seed(123)
    rng = random.Random(123)

    tokenizer = StarVWordIDTokenizer.load(TOKENIZER_52K_PATH)
    ckpt = torch.load(PRETRAINED_MODEL_PATH, map_location="cpu", weights_only=True)
    config = StarVBrainConfig(**ckpt["config"])
    model = StarVBrainLLM(config)
    model.load_state_dict(ckpt["model_state"])

    train_records, heldout_records = build_conversation_datasets()
    train_norm = {normalize_prompt(r["prompt"]) for r in train_records}
    heldout_norm = {normalize_prompt(r["prompt"]) for r in heldout_records}
    overlap = train_norm & heldout_norm
    if overlap:
        raise RuntimeError(f"Detected held-out prompt leakage: {overlap}")

    # Verify UNK coverage on natural conversation datasets
    unk_id = tokenizer.vocab["<UNK>"]
    total_tok = 0
    unk_tok = 0
    for rec in train_records[:200] + heldout_records:
        for tid in tokenizer.encode(f"{rec['prompt']} {rec['answer']}", add_bos=False, add_eos=False):
            total_tok += 1
            if tid == unk_id:
                unk_tok += 1

    train_samples = encode_sft_pairs(tokenizer, train_records, config.context_length)
    heldout_samples = encode_sft_pairs(tokenizer, heldout_records, config.context_length)
    pad_id = tokenizer.vocab["<PAD>"]

    init_ho_loss, init_ho_ppl = evaluate_sft_loss(model, heldout_samples, pad_id, config.vocab_size)
    print(
        f"StarVBrainLLM Post-training (Natural Conversation) | "
        f"train_samples={len(train_samples)} | heldout_samples={len(heldout_samples)} | "
        f"prompt_overlap=0 | conv_unk={unk_tok}/{total_tok} | "
        f"pretrained_heldout_loss={init_ho_loss:.4f} (ppl={init_ho_ppl:.2f})"
    )

    epochs = 18
    batch_size = 24
    lr = 1.2e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    steps_per_epoch = max(1, math.ceil(len(train_samples) / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(8, int(0.08 * total_steps))

    def _lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.10, 0.5 * (1.0 + math.cos(math.pi * progress)))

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

        score = 0.45 * ho_loss + 0.55 * train_loss
        if epoch >= 6 and score < best_score:
            best_score = score
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config.to_dict(),
                    "stage": "posttrain_natural_conversation",
                    "vocab_size": config.vocab_size,
                    "tokenizer_path": "ai_core/starv_brain_52k_tokenizer.json",
                    "pretrained_from": "ai_core/starv_brain_52k_pretrained.pt",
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
                FINAL_BRAIN_MODEL_PATH,
            )

    # Reload best checkpoint to sample deterministic live conversation responses
    best_ckpt = torch.load(FINAL_BRAIN_MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state"])
    model.eval()

    probe_prompts = [
        "Hello!",
        "Hey, how are you doing?",
        "Explain HTTP Cache-Control simply.",
        "Hi, can you help me out today?",  # unseen held-out
        "Why does CSS Grid help responsive layouts?",  # unseen held-out
        "In plain terms, what is post-training fine-tuning?",  # unseen held-out
    ]
    sample_outputs = []
    for p in probe_prompts:
        out = model.generate_text(tokenizer, p, max_new_tokens=45, temperature=0.0)
        sample_outputs.append({"prompt": p, "response": out})
        print(f"[Sample] Q: {p!r}\n         A: {out!r}")

    total_sec = time.perf_counter() - t_start
    report = {
        "stage": "posttrain_natural_conversation",
        "model_path": str(FINAL_BRAIN_MODEL_PATH.relative_to(PROJECT_ROOT)),
        "pretrained_path": str(PRETRAINED_MODEL_PATH.relative_to(PROJECT_ROOT)),
        "tokenizer_path": str(TOKENIZER_52K_PATH.relative_to(PROJECT_ROOT)),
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
    POSTTRAIN_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Post-training completed in {total_sec:.1f}s -> saved {FINAL_BRAIN_MODEL_PATH}")


if __name__ == "__main__":
    main()
