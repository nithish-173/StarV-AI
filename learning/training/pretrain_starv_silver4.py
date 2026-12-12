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
from learning.training.pretrain_starv_brain import iter_length_bucketed_batches
from learning.training.pretrain_starv_silver import build_silver_sequences

SILVER4_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_2_pretrain.jsonl"
SILVER4_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_2_tokenizer.json"
SILVER4_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_2_pretrained.pt"
SILVER4_PRETRAIN_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_silver_v4_2_pretrain_report.json"
SILVER3_CHECKPOINT_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_1.pt"
SILVER3_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_1_pretrained.pt"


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


def _warm_start_from_v4_1(model: StarVSilver4LLM, tokenizer: StarVWordIDTokenizer) -> int:
    """Copy V4.1 (250K) weights read-only and initialize 250K..499,999 from morphological roots/mean."""
    src_path = SILVER3_CHECKPOINT_PATH if SILVER3_CHECKPOINT_PATH.is_file() else SILVER3_PRETRAINED_PATH
    if not src_path.is_file():
        return 0
    v41_ckpt = torch.load(src_path, map_location="cpu", weights_only=True)
    v41_state = v41_ckpt.get("model_state", {})
    own_state = model.state_dict()
    copied = 0
    rows_copied = 0

    with torch.no_grad():
        for name, src_tensor in v41_state.items():
            if name not in own_state:
                continue
            dst_tensor = own_state[name]
            if src_tensor.shape == dst_tensor.shape:
                dst_tensor.copy_(src_tensor)
                copied += 1
            elif name == "token_embedding.weight" and src_tensor.shape[1] == dst_tensor.shape[1]:
                rows = min(src_tensor.shape[0], dst_tensor.shape[0])
                dst_tensor[:rows].copy_(src_tensor[:rows])
                rows_copied = rows
                copied += 1

        # Weight-tied lm_head shares storage with token_embedding; initialize new rows from lowercase/root or mean
        if rows_copied > 0 and rows_copied < dst_tensor_rows(own_state["token_embedding.weight"]):
            emb = own_state["token_embedding.weight"]
            base_mean = emb[8:rows_copied].mean(dim=0)
            torch.manual_seed(4201)
            for new_id in range(rows_copied, emb.shape[0]):
                tok = tokenizer.reverse_vocab.get(new_id, "")
                root_id = None
                if tok:
                    low = tok.lower()
                    cand = tokenizer.vocab.get(low)
                    if cand is not None and 8 <= cand < rows_copied:
                        root_id = cand
                    elif "_" in low:
                        for part in low.split("_"):
                            pc = tokenizer.vocab.get(part)
                            if pc is not None and 8 <= pc < rows_copied:
                                root_id = pc
                                break
                base_vec = emb[root_id] if root_id is not None else base_mean
                emb[new_id].copy_(base_vec + 0.01 * torch.randn_like(base_vec))

    return copied


def dst_tensor_rows(tensor: torch.Tensor) -> int:
    return int(tensor.shape[0])


def _evaluate_chunked(
    model: StarVSilver4LLM,
    sequences: list[tuple[list[int], list[int]]],
    pad_id: int,
    *,
    batch_size: int = 8,
    chunk_tokens: int = 64,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in iter_length_bucketed_batches(sequences, batch_size, pad_id, random.Random(0)):
            loss_t, valid = model.chunked_cross_entropy_loss(
                x, y, ignore_index=-100, chunk_tokens=chunk_tokens
            )
            if valid > 0:
                total_loss += float(loss_t.item()) * valid
                total_tokens += valid
    avg = total_loss / max(1, total_tokens)
    return avg, math.exp(min(avg, 20.0))


def main():
    args = sys.argv[1:]
    epochs = 1
    batch_size = 8
    grad_accum = 2
    chunk_tokens = 64
    if "--epochs" in args:
        idx = args.index("--epochs")
        if idx + 1 < len(args):
            epochs = max(1, int(args[idx + 1]))
    if "--batch-size" in args:
        idx = args.index("--batch-size")
        if idx + 1 < len(args):
            batch_size = max(2, int(args[idx + 1]))

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.manual_seed(42)
    rng = random.Random(42)

    tokenizer = StarVWordIDTokenizer.load(SILVER4_TOKENIZER_PATH)
    config = StarVSilver4Config(
        vocab_size=len(tokenizer.vocab),
        context_length=128,
        embedding_size=96,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_size=288,
        dropout=0.06,
        version="v4.2",
        version_name="Starv Silver-4",
    )
    model = StarVSilver4LLM(config)
    copied_tensors = _warm_start_from_v4_1(model, tokenizer)
    pad_id = tokenizer.vocab["<PAD>"]

    train_seqs, val_seqs, n_nat, n_sweep, n_val = build_silver_sequences(
        tokenizer, SILVER4_PRETRAIN_CORPUS_PATH, config.context_length
    )
    param_count = sum(p.numel() for p in model.parameters())
    total_tokens = sum(len(x) for x, _ in train_seqs)

    init_val_loss, init_val_ppl = _evaluate_chunked(
        model, val_seqs, pad_id, batch_size=batch_size, chunk_tokens=chunk_tokens
    )
    print(
        f"Starv Silver-4 (V4.2) Pre-training | params={param_count:,} | vocab={config.vocab_size} "
        f"| warm_start_tensors={copied_tensors} | natural={n_nat} | sweep={n_sweep} | val={n_val} "
        f"| tokens/epoch={total_tokens:,} | start_val_loss={init_val_loss:.4f} (ppl={init_val_ppl:.2f})",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=0.015)
    batches_per_epoch = max(1, math.ceil(len(train_seqs) / batch_size))
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / grad_accum))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(10, int(0.08 * total_steps))

    def _lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.15, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    history = []
    best_val_loss = float("inf")
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        run_loss = 0.0
        run_tokens = 0
        optimizer.zero_grad(set_to_none=True)
        step_in_epoch = 0

        for b_idx, (x, y) in enumerate(iter_length_bucketed_batches(train_seqs, batch_size, pad_id, rng), 1):
            loss_t, valid = model.chunked_cross_entropy_loss(
                x, y, ignore_index=-100, chunk_tokens=chunk_tokens
            )
            if valid <= 0:
                continue
            (loss_t / float(grad_accum)).backward()
            run_loss += float(loss_t.item()) * valid
            run_tokens += valid
            step_in_epoch += 1

            if (b_idx % grad_accum == 0) or (b_idx == batches_per_epoch):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if b_idx % 200 == 0 or b_idx == batches_per_epoch:
                print(
                    f"    [epoch {epoch}] batch {b_idx}/{batches_per_epoch} | avg_loss={run_loss / max(1, run_tokens):.4f} | elapsed={time.perf_counter() - ep_t0:.0f}s",
                    flush=True,
                )

        tr_loss = run_loss / max(1, run_tokens)
        val_loss, val_ppl = _evaluate_chunked(
            model, val_seqs, pad_id, batch_size=batch_size, chunk_tokens=chunk_tokens
        )
        ep_sec = time.perf_counter() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "train_ppl": round(math.exp(min(tr_loss, 20.0)), 2),
                "val_loss": round(val_loss, 4),
                "val_ppl": round(val_ppl, 2),
                "seconds": round(ep_sec, 1),
            }
        )
        print(
            f"  Epoch {epoch}/{epochs} ({ep_sec:.1f}s) | train_loss={tr_loss:.4f} | "
            f"val_loss={val_loss:.4f} (ppl={val_ppl:.2f})",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _atomic_torch_save(
                {
                    "version": "v4.2",
                    "version_name": "Starv Silver-4",
                    "stage": "pretrained_500k_multilingual",
                    "vocab_size": config.vocab_size,
                    "config": config.to_dict(),
                    "model_state": model.state_dict(),
                },
                SILVER4_PRETRAINED_PATH,
            )

    total_sec = time.perf_counter() - t0
    report = {
        "version": "v4.2",
        "version_name": "Starv Silver-4",
        "stage": "pretrain_500k_multilingual_connections",
        "model_path": str(SILVER4_PRETRAINED_PATH.relative_to(PROJECT_ROOT)),
        "tokenizer_path": str(SILVER4_TOKENIZER_PATH.relative_to(PROJECT_ROOT)),
        "warm_start_from": str(SILVER3_CHECKPOINT_PATH.relative_to(PROJECT_ROOT)),
        "warm_start_tensors": copied_tensors,
        "config": config.to_dict(),
        "param_count": param_count,
        "train_sequences": len(train_seqs),
        "tokens_per_epoch": total_tokens,
        "val_sequences": len(val_seqs),
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "chunk_tokens": chunk_tokens,
        "total_seconds": round(total_sec, 1),
        "history": history,
    }
    SILVER4_PRETRAIN_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Starv Silver-4 pre-trained checkpoint -> {SILVER4_PRETRAINED_PATH} (best_val_loss={best_val_loss:.4f}) in {total_sec:.1f}s")


if __name__ == "__main__":
    main()
