import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.llm_tokenizer import SPECIAL_TOKENS, StarVByteBPETokenizer
from ai_core.starv_llm import StarVLLM, StarVLLMConfig
from learning.training.build_starv_llm_v2_corpus import (
    CORPUS_HELDOUT_PATH,
    CORPUS_SUMMARY_PATH,
    CORPUS_TRAIN_PATH,
    write_corpus,
)
from learning.training.train_starv_llm import StarVChatDataset, _collate_batch

V2_MODEL_PATH = PROJECT_ROOT / "ai_core" / "starv_llm_v2.pt"
V2_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_llm_v2_tokenizer.json"
V2_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_llm_v2_training_report.json"


def _load_jsonl_pairs(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def train_byte_bpe_fast(texts, target_vocab_size=4096, min_frequency=2):
    """Train exact byte-level BPE merges quickly via incremental dirty-word updates."""
    base_size = len(SPECIAL_TOKENS) + 256
    if target_vocab_size < base_size:
        raise ValueError(f"target_vocab_size must be at least {base_size}.")

    vocab = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = len(vocab)

    word_freqs = Counter()
    for text in texts:
        if not text:
            continue
        for piece in StarVByteBPETokenizer._pretokenize(text):
            word_freqs[StarVByteBPETokenizer._word_to_byte_tokens(piece)] += 1

    words = list(word_freqs.keys())
    freqs = [word_freqs[w] for w in words]

    pair_counts = Counter()
    pair_to_words = defaultdict(set)
    for wid, (sym, freq) in enumerate(zip(words, freqs)):
        if len(sym) < 2:
            continue
        for idx in range(len(sym) - 1):
            pair = (sym[idx], sym[idx + 1])
            pair_counts[pair] += freq
            pair_to_words[pair].add(wid)

    merges = []
    while len(vocab) < target_vocab_size and pair_counts:
        best_pair, best_freq = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
        if best_freq < min_frequency:
            break

        merged_token = f"{best_pair[0]}+{best_pair[1]}"
        if merged_token in vocab:
            del pair_counts[best_pair]
            continue

        vocab[merged_token] = len(vocab)
        merges.append(best_pair)

        affected_wids = list(pair_to_words.get(best_pair, ()))
        for wid in affected_wids:
            old_sym = words[wid]
            freq = freqs[wid]
            # Subtract old pairs for this word
            for idx in range(len(old_sym) - 1):
                p = (old_sym[idx], old_sym[idx + 1])
                pair_counts[p] -= freq
                if pair_counts[p] <= 0:
                    pair_counts.pop(p, None)
                s = pair_to_words.get(p)
                if s is not None:
                    s.discard(wid)

            new_sym = StarVByteBPETokenizer._apply_merge(old_sym, best_pair, merged_token)
            words[wid] = new_sym
            for idx in range(len(new_sym) - 1):
                p = (new_sym[idx], new_sym[idx + 1])
                pair_counts[p] += freq
                pair_to_words[p].add(wid)

        pair_to_words.pop(best_pair, None)

    return StarVByteBPETokenizer(vocab=vocab, merges=merges)


def _iter_length_bucketed_batches(dataset, batch_size, rng, shuffle=True):
    """Group similar-length sequences into batches to minimize wasted PAD compute."""
    indices = list(range(len(dataset)))
    if shuffle:
        rng.shuffle(indices)
    # Sort within megabatches so batch pad lengths match tightly without deterministic order lock
    megabatch_size = max(batch_size * 8, batch_size)
    batches = []
    for start in range(0, len(indices), megabatch_size):
        mega = indices[start : start + megabatch_size]
        mega.sort(key=lambda idx: len(dataset[idx][0]))
        for b_start in range(0, len(mega), batch_size):
            batches.append(mega[b_start : b_start + batch_size])
    if shuffle:
        rng.shuffle(batches)
    for batch_idx in batches:
        yield [dataset[idx] for idx in batch_idx]


def _evaluate_loader(model, dataset, batch_size, pad_id, criterion, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            batch = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            input_ids, target_ids, loss_mask = _collate_batch(batch, pad_id=pad_id)
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            loss_mask = loss_mask.to(device)
            logits = model(input_ids)
            selected_logits = logits[loss_mask]
            selected_targets = target_ids[loss_mask]
            if selected_targets.numel() == 0:
                continue
            loss = criterion(selected_logits, selected_targets)
            tok_count = selected_targets.numel()
            total_loss += loss.item() * tok_count
            total_tokens += tok_count
    mean_loss = total_loss / max(total_tokens, 1)
    ppl = float(math.exp(min(mean_loss, 20.0)))
    return mean_loss, ppl, total_tokens


def train_starv_llm_v2(
    epochs=7,
    batch_size=32,
    learning_rate=2.2e-3,
    target_vocab_size=4096,
    seed=42,
):
    rng = random.Random(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    if not CORPUS_TRAIN_PATH.is_file() or not CORPUS_HELDOUT_PATH.is_file():
        write_corpus()

    train_records = _load_jsonl_pairs(CORPUS_TRAIN_PATH)
    heldout_records = _load_jsonl_pairs(CORPUS_HELDOUT_PATH)
    train_pairs = [(r["prompt"], r["answer"]) for r in train_records]
    heldout_pairs = [(r["prompt"], r["answer"]) for r in heldout_records]

    corpus_summary = (
        json.loads(CORPUS_SUMMARY_PATH.read_text(encoding="utf-8"))
        if CORPUS_SUMMARY_PATH.is_file()
        else {}
    )

    t0 = time.time()
    # Train tokenizer strictly on TRAIN pairs only (zero leakage from held-out prompts)
    train_texts = [f"<USER>{p}\n<ASSISTANT>{a}" for p, a in train_pairs]
    tokenizer = train_byte_bpe_fast(
        train_texts,
        target_vocab_size=target_vocab_size,
        min_frequency=2,
    )
    tok_elapsed = time.time() - t0
    print(
        f"Tokenizer built in {tok_elapsed:.2f}s | vocab={len(tokenizer.vocab)} | merges={len(tokenizer.merges)}",
        flush=True,
    )

    config = StarVLLMConfig(
        vocab_size=len(tokenizer.vocab),
        context_length=512,
        embedding_size=256,
        num_layers=5,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_size=640,
        dropout=0.06,
    )

    device = torch.device("cpu")
    model = StarVLLM(config).to(device)

    pad_id = tokenizer.vocab["<PAD>"]
    train_dataset = StarVChatDataset(train_pairs, tokenizer, max_length=256)
    heldout_dataset = StarVChatDataset(heldout_pairs, tokenizer, max_length=256)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
    )
    steps_per_epoch = max(1, math.ceil(len(train_dataset) / batch_size))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss()

    param_count = sum(p.numel() for p in model.parameters())
    print(
        f"Train samples: {len(train_dataset)} | Held-out samples: {len(heldout_dataset)} | Params: {param_count:,}",
        flush=True,
    )

    history = []
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_tokens = 0

        for raw_batch in _iter_length_bucketed_batches(
            train_dataset, batch_size, rng, shuffle=True
        ):
            input_ids, target_ids, loss_mask = _collate_batch(raw_batch, pad_id=pad_id)
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            loss_mask = loss_mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)
            selected_logits = logits[loss_mask]
            selected_targets = target_ids[loss_mask]

            loss = criterion(selected_logits, selected_targets)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite loss during StarVLLM V2 training.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            tok_count = selected_targets.numel()
            total_loss += loss.item() * tok_count
            total_tokens += tok_count

        train_loss = total_loss / max(total_tokens, 1)
        val_loss, val_ppl, _ = _evaluate_loader(
            model, heldout_dataset, batch_size, pad_id, criterion, device
        )
        elapsed = time.time() - start_time

        epoch_rec = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "heldout_loss": round(val_loss, 4),
            "heldout_perplexity": round(val_ppl, 2),
            "elapsed_seconds": round(elapsed, 1),
        }
        history.append(epoch_rec)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | train_loss={train_loss:.4f} | "
            f"heldout_loss={val_loss:.4f} | heldout_ppl={val_ppl:.2f} | {elapsed:.1f}s",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    final_val_loss, final_val_ppl, heldout_tokens = _evaluate_loader(
        model, heldout_dataset, batch_size, pad_id, criterion, device
    )

    tokenizer.save(V2_TOKENIZER_PATH)

    training_summary = {
        "model_name": "StarVLLM-v2",
        "corpus_total_words": corpus_summary.get("total_words"),
        "corpus_train_words": corpus_summary.get("train_words"),
        "corpus_heldout_words": corpus_summary.get("heldout_words"),
        "train_pairs": len(train_pairs),
        "heldout_pairs": len(heldout_pairs),
        "train_heldout_prompt_overlap": corpus_summary.get("train_heldout_prompt_overlap", 0),
        "vocab_size": len(tokenizer.vocab),
        "merges": len(tokenizer.merges),
        "parameters": param_count,
        "epochs_completed": epochs,
        "best_epoch": best_epoch,
        "best_heldout_loss": round(final_val_loss, 4),
        "best_heldout_perplexity": round(final_val_ppl, 2),
        "heldout_eval_tokens": heldout_tokens,
        "history": history,
    }

    checkpoint_payload = {
        "model_state": model.state_dict(),
        "config": config.to_dict(),
        "tokenizer_path": V2_TOKENIZER_PATH.name,
        "training_summary": training_summary,
    }
    V2_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_payload, V2_MODEL_PATH)

    V2_REPORT_PATH.write_text(
        json.dumps(
            {
                **training_summary,
                "model_file": str(V2_MODEL_PATH),
                "model_size_bytes": V2_MODEL_PATH.stat().st_size,
                "tokenizer_file": str(V2_TOKENIZER_PATH),
                "tokenizer_size_bytes": V2_TOKENIZER_PATH.stat().st_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved V2 checkpoint: {V2_MODEL_PATH} ({V2_MODEL_PATH.stat().st_size:,} bytes)")
    print(f"Saved V2 tokenizer: {V2_TOKENIZER_PATH} ({V2_TOKENIZER_PATH.stat().st_size:,} bytes)")
    return training_summary


def continue_training_v2(
    extra_epochs=14,
    batch_size=48,
    learning_rate=2.2e-3,
    seed=42,
):
    """Continue CPU training from existing starv_llm_v2.pt & v2 tokenizer cleanly."""
    rng = random.Random(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    tokenizer = StarVByteBPETokenizer.load(V2_TOKENIZER_PATH)
    ckpt = torch.load(V2_MODEL_PATH, map_location="cpu", weights_only=True)
    config = StarVLLMConfig(**ckpt["config"])
    model = StarVLLM(config).to(torch.device("cpu"))
    model.load_state_dict(ckpt["model_state"], strict=True)

    train_records = _load_jsonl_pairs(CORPUS_TRAIN_PATH)
    heldout_records = _load_jsonl_pairs(CORPUS_HELDOUT_PATH)
    train_pairs = [(r["prompt"], r["answer"]) for r in train_records]
    heldout_pairs = [(r["prompt"], r["answer"]) for r in heldout_records]
    corpus_summary = (
        json.loads(CORPUS_SUMMARY_PATH.read_text(encoding="utf-8"))
        if CORPUS_SUMMARY_PATH.is_file()
        else {}
    )

    pad_id = tokenizer.vocab["<PAD>"]
    train_dataset = StarVChatDataset(train_pairs, tokenizer, max_length=256)
    heldout_dataset = StarVChatDataset(heldout_pairs, tokenizer, max_length=256)
    device = torch.device("cpu")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
    )
    steps_per_epoch = max(1, math.ceil(len(train_dataset) / batch_size))
    total_steps = max(1, extra_epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss()

    prev_summary = ckpt.get("training_summary", {})
    prev_epochs = int(prev_summary.get("epochs_completed", 0))
    history = list(prev_summary.get("history", []))
    start_time = time.time()

    for epoch in range(extra_epochs):
        model.train()
        total_loss = 0.0
        total_tokens = 0
        for raw_batch in _iter_length_bucketed_batches(
            train_dataset, batch_size, rng, shuffle=True
        ):
            input_ids, target_ids, loss_mask = _collate_batch(raw_batch, pad_id=pad_id)
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            loss_mask = loss_mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)
            loss = criterion(logits[loss_mask], target_ids[loss_mask])
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite loss during continuation.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            tok_count = target_ids[loss_mask].numel()
            total_loss += loss.item() * tok_count
            total_tokens += tok_count

        train_loss = total_loss / max(total_tokens, 1)
        val_loss, val_ppl, heldout_tokens = _evaluate_loader(
            model, heldout_dataset, batch_size, pad_id, criterion, device
        )
        elapsed = time.time() - start_time
        global_epoch = prev_epochs + epoch + 1
        history.append({
            "epoch": global_epoch,
            "train_loss": round(train_loss, 4),
            "heldout_loss": round(val_loss, 4),
            "heldout_perplexity": round(val_ppl, 2),
            "elapsed_seconds": round(elapsed, 1),
        })
        print(
            f"Epoch {global_epoch:02d} (+{epoch+1}/{extra_epochs}) | train_loss={train_loss:.4f} | "
            f"heldout_loss={val_loss:.4f} | heldout_ppl={val_ppl:.2f} | {elapsed:.1f}s",
            flush=True,
        )

    final_val_loss, final_val_ppl, heldout_tokens = _evaluate_loader(
        model, heldout_dataset, batch_size, pad_id, criterion, device
    )
    param_count = sum(p.numel() for p in model.parameters())
    best_val_entry = min(history, key=lambda h: h["heldout_loss"])
    training_summary = {
        "model_name": "StarVLLM-v2",
        "corpus_total_words": corpus_summary.get("total_words"),
        "corpus_train_words": corpus_summary.get("train_words"),
        "corpus_heldout_words": corpus_summary.get("heldout_words"),
        "train_pairs": len(train_pairs),
        "heldout_pairs": len(heldout_pairs),
        "train_heldout_prompt_overlap": corpus_summary.get("train_heldout_prompt_overlap", 0),
        "vocab_size": len(tokenizer.vocab),
        "merges": len(tokenizer.merges),
        "parameters": param_count,
        "epochs_completed": prev_epochs + extra_epochs,
        "best_heldout_epoch": best_val_entry["epoch"],
        "best_heldout_loss": best_val_entry["heldout_loss"],
        "best_heldout_perplexity": best_val_entry["heldout_perplexity"],
        "final_train_loss": history[-1]["train_loss"],
        "final_heldout_loss": round(final_val_loss, 4),
        "final_heldout_perplexity": round(final_val_ppl, 2),
        "heldout_eval_tokens": heldout_tokens,
        "history": history,
    }
    checkpoint_payload = {
        "model_state": model.state_dict(),
        "config": config.to_dict(),
        "tokenizer_path": V2_TOKENIZER_PATH.name,
        "training_summary": training_summary,
    }
    torch.save(checkpoint_payload, V2_MODEL_PATH)
    V2_REPORT_PATH.write_text(
        json.dumps(
            {
                **training_summary,
                "model_file": str(V2_MODEL_PATH),
                "model_size_bytes": V2_MODEL_PATH.stat().st_size,
                "tokenizer_file": str(V2_TOKENIZER_PATH),
                "tokenizer_size_bytes": V2_TOKENIZER_PATH.stat().st_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Updated V2 checkpoint: {V2_MODEL_PATH} ({V2_MODEL_PATH.stat().st_size:,} bytes)", flush=True)
    return training_summary


if __name__ == "__main__":
    if "--resume" in sys.argv:
        continue_training_v2()
    else:
        write_corpus()
        train_starv_llm_v2()
