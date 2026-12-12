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

from ai_core.starv_silver_v4_1 import StarVSilver3Config, StarVSilver3LLM
from ai_core.word_id_tokenizer import StarVWordIDTokenizer
from learning.training.pretrain_starv_brain import (
    evaluate_pretrain_loss,
    iter_length_bucketed_batches,
)
from learning.training.pretrain_starv_silver import build_silver_sequences

SILVER3_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_1_pretrain.jsonl"
SILVER3_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_1_tokenizer.json"
SILVER3_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_1_pretrained.pt"
SILVER3_PRETRAIN_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_silver_v4_1_pretrain_report.json"
SILVER2_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_pretrained.pt"


def _warm_start_from_v4(model: StarVSilver3LLM, v4_path: Path) -> int:
    """Copy V4 (150K) weights & transformer layers read-only while keeping V4 untouched."""
    if not v4_path.is_file():
        return 0
    v4_ckpt = torch.load(v4_path, map_location="cpu", weights_only=True)
    v4_state = v4_ckpt.get("model_state", {})
    own_state = model.state_dict()
    copied = 0
    with torch.no_grad():
        for name, src_tensor in v4_state.items():
            if name not in own_state:
                continue
            dst_tensor = own_state[name]
            if src_tensor.shape == dst_tensor.shape:
                dst_tensor.copy_(src_tensor)
                copied += 1
            elif name in {"token_embedding.weight", "lm_head.weight"} and src_tensor.shape[1] == dst_tensor.shape[1]:
                rows = min(src_tensor.shape[0], dst_tensor.shape[0])
                dst_tensor[:rows].copy_(src_tensor[:rows])
                copied += 1
    return copied


def main():
    args = sys.argv[1:]
    epochs = 2
    batch_size = 16
    if "--epochs" in args:
        idx = args.index("--epochs")
        if idx + 1 < len(args):
            epochs = max(1, int(args[idx + 1]))
    if "--batch-size" in args:
        idx = args.index("--batch-size")
        if idx + 1 < len(args):
            batch_size = max(8, int(args[idx + 1]))

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.manual_seed(42)
    rng = random.Random(42)

    tokenizer = StarVWordIDTokenizer.load(SILVER3_TOKENIZER_PATH)
    config = StarVSilver3Config(
        vocab_size=len(tokenizer.vocab),
        context_length=128,
        embedding_size=96,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_size=288,
        dropout=0.06,
        version="v4.1",
        version_name="Starv Silver-3",
    )
    model = StarVSilver3LLM(config)
    copied_tensors = _warm_start_from_v4(model, SILVER2_PRETRAINED_PATH)
    pad_id = tokenizer.vocab["<PAD>"]

    train_seqs, val_seqs, n_nat, n_sweep, n_val = build_silver_sequences(
        tokenizer, SILVER3_PRETRAIN_CORPUS_PATH, config.context_length
    )
    param_count = sum(p.numel() for p in model.parameters())
    total_tokens = sum(len(x) for x, _ in train_seqs)

    print(
        f"Starv Silver-3 (V4.1) Pre-training | params={param_count:,} | vocab={config.vocab_size} "
        f"| warm_start_tensors={copied_tensors} | train_seqs={len(train_seqs)} (nat={n_nat}*2 + sweep={n_sweep}) "
        f"| tokens/epoch={total_tokens:,} | val={n_val} | epochs={epochs} | batch_size={batch_size}",
        flush=True,
    )

    lr = 2.0e-3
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
            del logits, loss

            if batch_idx % 50 == 0 or batch_idx == steps_per_epoch:
                avg_loss = running_loss / max(1, running_tokens)
                elapsed = time.perf_counter() - ep_t0
                print(
                    f"  Epoch {epoch}/{epochs} | batch {batch_idx}/{steps_per_epoch} "
                    f"| train_loss={avg_loss:.4f} | ppl={math.exp(min(avg_loss, 20)):.2f} "
                    f"| elapsed={elapsed:.1f}s",
                    flush=True,
                )

        train_loss = running_loss / max(1, running_tokens)
        val_loss, val_ppl = evaluate_pretrain_loss(model, val_seqs, pad_id, config.vocab_size)
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_ppl": round(math.exp(min(train_loss, 20)), 2),
            "val_loss": round(val_loss, 4),
            "val_ppl": round(val_ppl, 2),
            "seconds": round(ep_sec, 1),
        }
        history.append(row)
        print(
            f"Epoch {epoch} complete ({ep_sec:.1f}s) | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} (ppl={val_ppl:.2f})",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "version": "v4.1",
                    "version_name": "Starv Silver-3",
                    "stage": "pretrained_250k_words",
                    "vocab_size": config.vocab_size,
                    "config": {
                        "vocab_size": config.vocab_size,
                        "context_length": config.context_length,
                        "embedding_size": config.embedding_size,
                        "num_layers": config.num_layers,
                        "num_heads": config.num_heads,
                        "num_kv_heads": config.num_kv_heads,
                        "ffn_hidden_size": config.ffn_hidden_size,
                        "rms_norm_eps": config.rms_norm_eps,
                        "rope_theta": config.rope_theta,
                        "dropout": config.dropout,
                        "version": config.version,
                        "version_name": config.version_name,
                    },
                    "model_state": model.state_dict(),
                },
                SILVER3_PRETRAINED_PATH,
            )

    total_sec = time.perf_counter() - t_start
    report = {
        "version": "v4.1",
        "version_name": "Starv Silver-3",
        "stage": "pretrain_250k_multilingual_connections",
        "model_path": str(SILVER3_PRETRAINED_PATH.relative_to(PROJECT_ROOT)),
        "tokenizer_path": str(SILVER3_TOKENIZER_PATH.relative_to(PROJECT_ROOT)),
        "warm_start_from": str(SILVER2_PRETRAINED_PATH.relative_to(PROJECT_ROOT)) if copied_tensors else None,
        "warm_start_tensors": copied_tensors,
        "config": {
            "vocab_size": config.vocab_size,
            "context_length": config.context_length,
            "embedding_size": config.embedding_size,
            "num_layers": config.num_layers,
            "num_heads": config.num_heads,
            "num_kv_heads": config.num_kv_heads,
            "ffn_hidden_size": config.ffn_hidden_size,
            "rms_norm_eps": config.rms_norm_eps,
            "rope_theta": config.rope_theta,
            "dropout": config.dropout,
            "version": config.version,
            "version_name": config.version_name,
        },
        "param_count": param_count,
        "train_sequences": len(train_seqs),
        "tokens_per_epoch": total_tokens,
        "val_sequences": len(val_seqs),
        "epochs": epochs,
        "batch_size": batch_size,
        "total_seconds": round(total_sec, 1),
        "history": history,
    }
    SILVER3_PRETRAIN_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SILVER3_PRETRAIN_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Starv Silver-3 pretrained checkpoint -> {SILVER3_PRETRAINED_PATH} in {total_sec:.1f}s")


if __name__ == "__main__":
    main()
