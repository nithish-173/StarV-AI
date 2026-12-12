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
from learning.training.pretrain_starv_brain import (
    evaluate_pretrain_loss,
    iter_length_bucketed_batches,
)

SILVER_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v3_pretrain.jsonl"
SILVER_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v3_tokenizer.json"
SILVER_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v3_pretrained.pt"
SILVER_PRETRAIN_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_silver_v3_pretrain_report.json"


def build_silver_sequences(tokenizer: StarVWordIDTokenizer, corpus_path: Path, max_ctx: int):
    """Build length-capped next-word prediction sequences covering all 100K word IDs."""
    natural_docs = []
    sweep_docs = []

    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("source") == "word_connection_sweep":
                sweep_docs.append(d)
            else:
                natural_docs.append(d)

    rng = random.Random(42)
    rng.shuffle(natural_docs)
    # Reserve validation from natural multi-domain prose cleanly
    val_count = min(90, max(40, len(natural_docs) // 16))
    val_docs = natural_docs[:val_count]
    train_natural = natural_docs[val_count:]

    # Repeat natural prose 2x while running full sweep across ALL 100K word IDs every epoch
    train_docs = train_natural * 2 + sweep_docs

    def _encode(doc_list):
        seqs = []
        for d in doc_list:
            txt = f"{d['topic']}: {d['text']}" if d.get("topic") else str(d.get("text", ""))
            ids = tokenizer.encode(txt, add_bos=True, add_eos=True)
            if len(ids) > max_ctx + 1:
                ids = ids[: max_ctx + 1]
            if len(ids) < 6:
                continue
            seqs.append((ids[:-1], ids[1:]))
        return seqs

    train_seqs = _encode(train_docs)
    val_seqs = _encode(val_docs)
    return train_seqs, val_seqs, len(train_natural), len(sweep_docs), len(val_docs)


def main():
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.manual_seed(42)
    rng = random.Random(42)

    tokenizer = StarVWordIDTokenizer.load(SILVER_TOKENIZER_PATH)
    config = StarVSilverConfig(
        vocab_size=len(tokenizer.vocab),
        context_length=192,
        embedding_size=128,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_size=384,
        dropout=0.06,
        version="v3",
        version_name="Starv Silver",
    )
    model = StarVSilverLLM(config)
    pad_id = tokenizer.vocab["<PAD>"]

    train_seqs, val_seqs, n_nat, n_sweep, n_val = build_silver_sequences(
        tokenizer, SILVER_PRETRAIN_CORPUS_PATH, config.context_length
    )
    param_count = sum(p.numel() for p in model.parameters())
    total_tokens = sum(len(x) for x, _ in train_seqs)

    print(
        f"Starv Silver (V3) Pre-training | params={param_count:,} | vocab={config.vocab_size} "
        f"| train_seqs={len(train_seqs)} (nat={n_nat}*2 + sweep={n_sweep}) | tokens/epoch={total_tokens:,} | val={n_val}"
    )

    epochs = 3
    batch_size = 48
    lr = 1.8e-3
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
        batch_idx = 0

        for x, y in iter_length_bucketed_batches(train_seqs, batch_size, pad_id, rng):
            batch_idx += 1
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

            if batch_idx % 50 == 0:
                print(
                    f"  [Epoch {epoch}/{epochs}] batch {batch_idx}/{steps_per_epoch} "
                    f"avg_loss={running_loss / max(1, running_tokens):.4f}"
                )

        train_loss = running_loss / max(1, running_tokens)
        train_ppl = math.exp(min(20.0, train_loss))
        val_loss, val_ppl = evaluate_pretrain_loss(model, val_seqs, pad_id, config.vocab_size, batch_size=48)
        ep_sec = time.perf_counter() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_ppl": round(train_ppl, 2),
                "val_loss": round(val_loss, 4),
                "val_ppl": round(val_ppl, 2),
                "seconds": round(ep_sec, 1),
            }
        )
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
                    "version": "v3",
                    "version_name": "Starv Silver",
                    "stage": "pretrain_100k_connections",
                    "vocab_size": config.vocab_size,
                    "tokenizer_path": "ai_core/starv_silver_v3_tokenizer.json",
                    "pretrain_metrics": {
                        "best_epoch": epoch,
                        "best_val_loss": round(best_val_loss, 4),
                        "best_val_ppl": round(val_ppl, 2),
                        "final_train_loss": round(train_loss, 4),
                        "tokens_per_epoch": total_tokens,
                    },
                },
                SILVER_PRETRAINED_PATH,
            )

    total_sec = time.perf_counter() - t_start
    report = {
        "version": "v3",
        "version_name": "Starv Silver",
        "stage": "pretrain_100k_connections",
        "model_path": str(SILVER_PRETRAINED_PATH.relative_to(PROJECT_ROOT)),
        "tokenizer_path": str(SILVER_TOKENIZER_PATH.relative_to(PROJECT_ROOT)),
        "config": config.to_dict(),
        "param_count": param_count,
        "train_sequences": len(train_seqs),
        "tokens_per_epoch": total_tokens,
        "val_sequences": len(val_seqs),
        "epochs": epochs,
        "total_seconds": round(total_sec, 1),
        "history": history,
    }
    SILVER_PRETRAIN_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Starv Silver pre-training completed in {total_sec:.1f}s -> saved {SILVER_PRETRAINED_PATH}")


if __name__ == "__main__":
    main()
