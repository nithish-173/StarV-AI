"""P6 Isolated StarV LM Training Pipeline for StarV_V4-BPE-Exp (fail-closed on P3 & P5 gates)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from p2_corpus.isolation import EXP_ROOT, REPO_ROOT, load_baseline_snapshot, verify_protected_checkpoints
from tokenizer import StarVMultilingualCodeBPETokenizer

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_core.starv_llm import StarVLLM, StarVLLMConfig

DEFAULT_P3_REPORT = EXP_ROOT / "p3_corpus" / "reports" / "p3_validation_and_leakage_report.json"
DEFAULT_P3_TRAIN = EXP_ROOT / "p3_corpus" / "splits" / "train.jsonl"
DEFAULT_P3_VAL = EXP_ROOT / "p3_corpus" / "splits" / "validation.jsonl"
DEFAULT_P5_REPORT = EXP_ROOT / "p5_eval" / "reports" / "p5_evaluation_report.json"
DEFAULT_P6_DIR = EXP_ROOT / "p6_lm"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".p6_tmp_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _pack_sequences(
    records: list[dict[str, Any]],
    tokenizer: StarVMultilingualCodeBPETokenizer,
    context_length: int,
) -> tuple[list[tuple[list[int], list[int]]], int, int]:
    """Encode records and pack token streams into causal (input, target) chunks."""
    pad_id = tokenizer.vocab["<PAD>"]
    stream: list[int] = []
    used_records = 0
    for rec in records:
        text = rec.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        if len(ids) >= 2:
            stream.extend(ids)
            used_records += 1

    if len(stream) < 2:
        return [], used_records, len(stream)

    blocks: list[tuple[list[int], list[int]]] = []
    step = max(1, int(context_length))
    for start in range(0, len(stream) - 1, step):
        chunk = stream[start : start + step + 1]
        if len(chunk) < 2:
            continue
        inp = chunk[:-1]
        tgt = chunk[1:]
        if len(inp) < step:
            pad_len = step - len(inp)
            inp = inp + [pad_id] * pad_len
            tgt = tgt + [-100] * pad_len
        blocks.append((inp, tgt))
    return blocks, used_records, len(stream)


def _evaluate_blocks(
    model: StarVLLM,
    blocks: list[tuple[list[int], list[int]]],
    batch_size: int = 16,
) -> tuple[float, float, int]:
    """Compute token-weighted cross-entropy loss and perplexity over packed blocks."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i in range(0, len(blocks), batch_size):
            batch = blocks[i : i + batch_size]
            x = torch.tensor([b[0] for b in batch], dtype=torch.long)
            y = torch.tensor([b[1] for b in batch], dtype=torch.long)
            logits = model(x)
            nll = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
                ignore_index=-100,
                reduction="sum",
            )
            valid = int((y != -100).sum().item())
            total_nll += float(nll.item())
            total_tokens += valid

    avg_loss = total_nll / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    return round(avg_loss, 4), round(ppl, 4), total_tokens


@dataclass(frozen=True, slots=True)
class P6LMConfig:
    """Hyperparameters for isolated StarV_V4-BPE-Exp P6 causal LM training."""

    context_length: int = 128
    embedding_size: int = 192
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 2
    ffn_hidden_size: int = 512
    dropout: float = 0.05
    epochs: int = 2
    batch_size: int = 16
    learning_rate: float = 8e-4
    weight_decay: float = 0.01
    seed: int = 42


@dataclass(frozen=True, slots=True)
class P6TrainingResult:
    """Summary returned by isolated P6 StarV LM training."""

    status: str
    checkpoint_path: Path
    checkpoint_sha256: str
    report_path: Path
    vocab_size: int
    parameter_count: int
    train_sequences: int
    val_sequences: int
    initial_val_loss: float
    final_train_loss: float
    final_val_loss: float
    final_val_perplexity: float


class P6LMTrainer:
    """Trains an isolated StarVLLM checkpoint strictly on P3 train split using P4 BPE."""

    def __init__(
        self,
        *,
        p3_report_path: Path = DEFAULT_P3_REPORT,
        p3_train_path: Path = DEFAULT_P3_TRAIN,
        p3_val_path: Path = DEFAULT_P3_VAL,
        p5_report_path: Path = DEFAULT_P5_REPORT,
        output_dir: Path = DEFAULT_P6_DIR,
        repo_root: Path = REPO_ROOT,
    ) -> None:
        self.p3_report_path = Path(p3_report_path)
        self.p3_train_path = Path(p3_train_path)
        self.p3_val_path = Path(p3_val_path)
        self.p5_report_path = Path(p5_report_path)
        self.output_dir = Path(output_dir)
        self.repo_root = Path(repo_root)

    def train(
        self,
        *,
        config: P6LMConfig | None = None,
        tokenizer_path: Path | None = None,
        allow_unapproved_pilot: bool = False,
    ) -> P6TrainingResult:
        cfg = config or P6LMConfig()
        if not self.p3_report_path.is_file():
            raise FileNotFoundError(f"P3 validation report not found: {self.p3_report_path}")
        if not self.p5_report_path.is_file() and tokenizer_path is None:
            raise FileNotFoundError(f"P5 evaluation report not found: {self.p5_report_path}")

        p3_report = json.loads(self.p3_report_path.read_text(encoding="utf-8"))
        p3_freeze = str(p3_report.get("freeze_status", "UNKNOWN"))
        p5_report = (
            json.loads(self.p5_report_path.read_text(encoding="utf-8"))
            if self.p5_report_path.is_file()
            else {}
        )
        p5_decision = str(p5_report.get("p5_decision", "UNKNOWN"))

        if not allow_unapproved_pilot:
            if p3_freeze != "FROZEN_FOR_P4":
                raise RuntimeError(
                    f"P6 training blocked fail-closed: P3 freeze_status is {p3_freeze!r}."
                )
            if p5_decision != "PASS_APPROVED_FOR_LM_EXPERIMENT":
                raise RuntimeError(
                    f"P6 training blocked fail-closed: P5 decision is {p5_decision!r}."
                )

        tok_path = Path(tokenizer_path or p5_report["candidate_tokenizer_path"])
        if not tok_path.is_file():
            raise FileNotFoundError(f"Approved P4 BPE tokenizer not found: {tok_path}")
        tokenizer = StarVMultilingualCodeBPETokenizer.load(tok_path)
        tok_sha256 = hashlib.sha256(tok_path.read_bytes()).hexdigest()

        train_records = [
            json.loads(line)
            for line in self.p3_train_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        val_records = [
            json.loads(line)
            for line in self.p3_val_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        train_blocks, train_rec_used, train_tok_count = _pack_sequences(
            train_records, tokenizer, cfg.context_length
        )
        val_blocks, val_rec_used, val_tok_count = _pack_sequences(
            val_records, tokenizer, cfg.context_length
        )
        if not train_blocks or not val_blocks:
            raise ValueError("P6 training requires non-empty packed train and validation sequences.")

        torch.manual_seed(cfg.seed)
        rng = random.Random(cfg.seed)

        model_cfg = StarVLLMConfig(
            vocab_size=len(tokenizer.vocab),
            context_length=cfg.context_length,
            embedding_size=cfg.embedding_size,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_kv_heads,
            ffn_hidden_size=cfg.ffn_hidden_size,
            dropout=cfg.dropout,
        )
        model = StarVLLM(model_cfg)
        param_count = sum(p.numel() for p in model.parameters())

        init_val_loss, init_val_ppl, val_eval_tokens = _evaluate_blocks(
            model, val_blocks, batch_size=cfg.batch_size
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        total_steps = max(1, cfg.epochs * max(1, math.ceil(len(train_blocks) / cfg.batch_size)))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_steps,
            eta_min=cfg.learning_rate * 0.1,
        )

        epoch_history: list[dict[str, Any]] = []
        final_train_loss = init_val_loss
        final_val_loss = init_val_loss
        final_val_ppl = init_val_ppl

        for epoch in range(1, cfg.epochs + 1):
            model.train()
            shuffled = list(train_blocks)
            rng.shuffle(shuffled)
            epoch_nll = 0.0
            epoch_tokens = 0
            steps = 0

            for start in range(0, len(shuffled), cfg.batch_size):
                batch = shuffled[start : start + cfg.batch_size]
                x = torch.tensor([b[0] for b in batch], dtype=torch.long)
                y = torch.tensor([b[1] for b in batch], dtype=torch.long)

                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    y.view(-1),
                    ignore_index=-100,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                valid = int((y != -100).sum().item())
                epoch_nll += float(loss.item()) * valid
                epoch_tokens += valid
                steps += 1

            final_train_loss = round(epoch_nll / max(1, epoch_tokens), 4)
            final_val_loss, final_val_ppl, _ = _evaluate_blocks(
                model, val_blocks, batch_size=cfg.batch_size
            )
            epoch_history.append(
                {
                    "epoch": epoch,
                    "steps": steps,
                    "train_tokens": epoch_tokens,
                    "train_loss": final_train_loss,
                    "val_loss": final_val_loss,
                    "val_perplexity": final_val_ppl,
                }
            )

        status_label = (
            "PRODUCTION_P6_TRAINED"
            if p3_freeze == "FROZEN_FOR_P4" and p5_decision == "PASS_APPROVED_FOR_LM_EXPERIMENT"
            else "PILOT_P6_NOT_PRODUCTION"
        )
        ckpt_name = (
            "starv_v4_bpe_lm.pt"
            if status_label == "PRODUCTION_P6_TRAINED"
            else "starv_v4_bpe_lm_pilot.pt"
        )
        ckpt_path = self.output_dir / "artifacts" / ckpt_name
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "experiment": "StarV_V4-BPE-Exp",
                "phase": "P6_StarV_LM_Training",
                "status": status_label,
                "config": model_cfg.to_dict(),
                "p6_training_config": asdict(cfg),
                "tokenizer_path": str(tok_path),
                "tokenizer_sha256": tok_sha256,
                "epoch_history": epoch_history,
                "model_state_dict": model.state_dict(),
            },
            ckpt_path,
        )
        ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

        checkpoint_digests = verify_protected_checkpoints(repo_root=self.repo_root)
        baseline = load_baseline_snapshot()

        report_payload = {
            "experiment": "StarV_V4-BPE-Exp",
            "phase": "P6_StarV_LM_Training",
            "generated_at": _now_iso(),
            "status": status_label,
            "gates": {
                "p3_freeze_status": p3_freeze,
                "p5_decision": p5_decision,
            },
            "model_config": model_cfg.to_dict(),
            "training_config": asdict(cfg),
            "parameter_count": param_count,
            "data": {
                "train_records_used": train_rec_used,
                "train_tokens": train_tok_count,
                "train_sequences": len(train_blocks),
                "val_records_used": val_rec_used,
                "val_tokens": val_tok_count,
                "val_sequences": len(val_blocks),
                "val_eval_tokens": val_eval_tokens,
            },
            "metrics": {
                "initial_val_loss": init_val_loss,
                "initial_val_perplexity": init_val_ppl,
                "final_train_loss": final_train_loss,
                "final_val_loss": final_val_loss,
                "final_val_perplexity": final_val_ppl,
                "epoch_history": epoch_history,
            },
            "artifact": {
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": ckpt_sha256,
                "tokenizer_path": str(tok_path),
                "tokenizer_sha256": tok_sha256,
            },
            "protected_integrity": {
                **checkpoint_digests,
                "baseline_960_count": baseline.record_count,
                "production_models_modified": False,
            },
        }
        report_path = self.output_dir / "reports" / "p6_training_report.json"
        _atomic_write_json(report_path, report_payload)

        return P6TrainingResult(
            status=status_label,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=ckpt_sha256,
            report_path=report_path,
            vocab_size=model_cfg.vocab_size,
            parameter_count=param_count,
            train_sequences=len(train_blocks),
            val_sequences=len(val_blocks),
            initial_val_loss=init_val_loss,
            final_train_loss=final_train_loss,
            final_val_loss=final_val_loss,
            final_val_perplexity=final_val_ppl,
        )


def run_p6_lm_training(
    *,
    config: P6LMConfig | None = None,
    allow_unapproved_pilot: bool = False,
) -> P6TrainingResult:
    return P6LMTrainer().train(
        config=config,
        allow_unapproved_pilot=allow_unapproved_pilot,
    )
