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

from ai_core.starv_silver_v4 import StarVSilver2Config, StarVSilver2LLM
from ai_core.word_id_tokenizer import StarVWordIDTokenizer
from learning.training.pretrain_starv_brain import (
    evaluate_pretrain_loss,
    iter_length_bucketed_batches,
)
from learning.training.pretrain_starv_silver import build_silver_sequences

SILVER2_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_pretrain.jsonl"
SILVER2_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_tokenizer.json"
SILVER2_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_pretrained.pt"
SILVER2_PRETRAIN_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_silver_v4_pretrain_report.json"


def main():
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.manual_seed(42)
    rng = random.Random(42)

    tokenizer = StarVWordIDTokenizer.load(SILVER2_TOKENIZER_PATH)
    config = StarVSilver2Config(
        vocab_size=len(tokenizer.vocab),
        context_length=128,
        embedding_size=96,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_size=288,
        dropout=0.06,
        version="v4",
        version_name="Starv Silver-2",
    )
    model = StarVSilver2LLM(config)
    pad_id = tokenizer.vocab["<PAD>"]

    train_seqs, val_seqs, n_nat, n_sweep, n_val = build_silver_sequences(
        tokenizer, SILVER2_PRETRAIN_CORPUS_PATH, config.context_length
    )
    param_count = sum(p.numel() for p in model.parameters())
    total_tokens = sum(len(x) for x, _ in train_seqs)

    print(
        f"Starv Silver-2 (V4) Pre-training | params={param_count:,} | vocab={config.vocab_size} "
        f"| train_seqs={len(train_seqs)} (nat={n_nat}*2 + sweep={n_sweep}) | tokens/epoch={total_tokens:,} | val={n_val}"
    )

    epochs = 2
    batch_size = 24
    lr = 2.2e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(train_seqs) / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(10, int(0.08 * total_steps))

    def _lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.20, 0.5 * (1.0 + math.cos(math.pi * progress)))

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

            if batch_idx % 100 == 0:
                print(
                    f"  [Epoch {epoch}/{epochs}] batch {batch_idx}/{steps_per_epoch} "
                    f"avg_loss={running_loss / max(1, running_tokens):.4f}"
                )

        train_loss = running_loss / max(1, running_tokens)
        train_ppl = math.exp(min(20.0, train_loss))
        val_loss, val_ppl = evaluate_pretrain_loss(model, val_seqs, pad_id, config.vocab_size, batch_size=24)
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
                    "version": "v4",
                    "version_name": "Starv Silver-2",
                    "stage": "pretrain_150k_google_connections",
                    "vocab_size": config.vocab_size,
                    "tokenizer_path": "ai_core/starv_silver_v4_tokenizer.json",
                    "pretrain_metrics": {
                        "best_epoch": epoch,
                        "best_val_loss": round(best_val_loss, 4),
                        "best_val_ppl": round(val_ppl, 2),
                        "final_train_loss": round(train_loss, 4),
                        "tokens_per_epoch": total_tokens,
                    },
                },
                SILVER2_PRETRAINED_PATH,
            )

    total_sec = time.perf_counter() - t_start
    report = {
        "version": "v4",
        "version_name": "Starv Silver-2",
        "stage": "pretrain_150k_google_connections",
        "model_path": str(SILVER2_PRETRAINED_PATH.relative_to(PROJECT_ROOT)),
        "tokenizer_path": str(SILVER2_TOKENIZER_PATH.relative_to(PROJECT_ROOT)),
        "config": config.to_dict(),
        "param_count": param_count,
        "train_sequences": len(train_seqs),
        "tokens_per_epoch": total_tokens,
        "val_sequences": len(val_seqs),
        "epochs": epochs,
        "total_seconds": round(total_sec, 1),
        "history": history,
    }
    SILVER2_PRETRAIN_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Starv Silver-2 pre-training completed in {total_sec:.1f}s -> saved {SILVER2_PRETRAINED_PATH}")


if __name__ == "__main__":
    main()
