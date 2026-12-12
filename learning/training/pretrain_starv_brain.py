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

PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_brain_google_pretrain.jsonl"
TOKENIZER_52K_PATH = PROJECT_ROOT / "ai_core" / "starv_brain_52k_tokenizer.json"
PRETRAINED_MODEL_PATH = PROJECT_ROOT / "ai_core" / "starv_brain_52k_pretrained.pt"
PRETRAIN_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_brain_52k_pretrain_report.json"


def iter_length_bucketed_batches(samples, batch_size, pad_id, rng):
    """Yield (x, y) tensors grouped by similar sequence length to minimize padding."""
    indexed = sorted(range(len(samples)), key=lambda i: len(samples[i][0]))
    buckets = [indexed[i : i + batch_size] for i in range(0, len(indexed), batch_size)]
    rng.shuffle(buckets)
    for bucket in buckets:
        max_len = max(len(samples[i][0]) for i in bucket)
        bsz = len(bucket)
        x = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        y = torch.full((bsz, max_len), -100, dtype=torch.long)
        for row, idx in enumerate(bucket):
            inp, tgt = samples[idx]
            n = len(inp)
            x[row, :n] = torch.tensor(inp, dtype=torch.long)
            y[row, :n] = torch.tensor(tgt, dtype=torch.long)
        yield x, y


def build_pretrain_sequences(tokenizer, corpus_path: Path, max_ctx: int):
    """Build causal next-word pre-training (input, target) sequences from prose docs."""
    docs = []
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            docs.append(json.loads(line))

    rng = random.Random(42)
    rng.shuffle(docs)
    val_count = max(32, min(80, len(docs) // 18))
    val_docs = docs[:val_count]
    train_docs = docs[val_count:]

    # Give curated Google public documentation prose higher sampling weight during pre-training
    # while keeping local domain prose balanced across topics so CPU epochs stay ~45s.
    google_train_docs = [
        d for d in train_docs
        if "." in str(d.get("source", "")) and not str(d.get("source", "")).startswith("local_")
    ]
    knowledge_docs = [
        d for d in train_docs if str(d.get("source", "")) == "local_knowledge"
    ]
    other_docs = [
        d for d in train_docs
        if d not in google_train_docs and d not in knowledge_docs
    ]
    rng.shuffle(other_docs)
    weighted_train_docs = (
        google_train_docs * 8
        + knowledge_docs * 3
        + other_docs[:550]
    )

    def _encode_doc_list(doc_list):
        seqs = []
        for d in doc_list:
            text = f"{d.get('topic', '')}: {d.get('text', '')}".strip()
            ids = tokenizer.encode(text, add_bos=True, add_eos=True)
            if len(ids) > max_ctx + 1:
                ids = ids[: max_ctx + 1]
            if len(ids) < 6:
                continue
            seqs.append((ids[:-1], ids[1:]))
        return seqs

    train_seqs = _encode_doc_list(weighted_train_docs)
    val_seqs = _encode_doc_list(val_docs)
    return train_seqs, val_seqs, len(train_docs), len(val_docs)


@torch.no_grad()
def evaluate_pretrain_loss(model, samples, pad_id, vocab_size, batch_size=48):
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
    torch.manual_seed(42)
    rng = random.Random(42)

    tokenizer = StarVWordIDTokenizer.load(TOKENIZER_52K_PATH)
    config = StarVBrainConfig(
        vocab_size=len(tokenizer.vocab),
        context_length=160,
        embedding_size=160,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_size=448,
        dropout=0.06,
    )
    model = StarVBrainLLM(config)
    pad_id = tokenizer.vocab["<PAD>"]

    train_seqs, val_seqs, n_train_docs, n_val_docs = build_pretrain_sequences(
        tokenizer, PRETRAIN_CORPUS_PATH, config.context_length
    )
    param_count = sum(p.numel() for p in model.parameters())
    print(
        f"StarVBrainLLM Pre-training | params={param_count:,} | vocab={config.vocab_size} "
        f"| train_docs={n_train_docs} (weighted_seqs={len(train_seqs)}) | val_docs={n_val_docs} (val_seqs={len(val_seqs)})"
    )

    epochs = 8
    batch_size = 32
    lr = 1.5e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(train_seqs) / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(10, int(0.08 * total_steps))

    def _lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.15, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    best_val_loss = float("inf")
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_tokens = 0

        for x, y in iter_length_bucketed_batches(train_seqs, batch_size, pad_id, rng):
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
        val_loss, val_ppl = evaluate_pretrain_loss(model, val_seqs, pad_id, config.vocab_size, batch_size)
        ep_sec = time.perf_counter() - ep_t0

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_ppl": round(train_ppl, 2),
            "val_loss": round(val_loss, 4),
            "val_ppl": round(val_ppl, 2),
            "seconds": round(ep_sec, 1),
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} (ppl={train_ppl:.2f}) "
            f"| val_loss={val_loss:.4f} (ppl={val_ppl:.2f}) | {ep_sec:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config.to_dict(),
                    "stage": "pretrain",
                    "vocab_size": config.vocab_size,
                    "tokenizer_path": "ai_core/starv_brain_52k_tokenizer.json",
                    "pretrain_metrics": {
                        "best_epoch": epoch,
                        "best_val_loss": round(best_val_loss, 4),
                        "best_val_ppl": round(val_ppl, 2),
                        "final_train_loss": round(train_loss, 4),
                    },
                },
                PRETRAINED_MODEL_PATH,
            )

    total_sec = time.perf_counter() - t_start
    report = {
        "stage": "pretrain",
        "model_path": str(PRETRAINED_MODEL_PATH.relative_to(PROJECT_ROOT)),
        "tokenizer_path": str(TOKENIZER_52K_PATH.relative_to(PROJECT_ROOT)),
        "config": config.to_dict(),
        "param_count": param_count,
        "train_docs": n_train_docs,
        "val_docs": n_val_docs,
        "weighted_train_sequences": len(train_seqs),
        "epochs": epochs,
        "total_seconds": round(total_sec, 1),
        "history": history,
    }
    PRETRAIN_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Pre-training completed in {total_sec:.1f}s -> saved {PRETRAINED_MODEL_PATH}")


if __name__ == "__main__":
    main()
