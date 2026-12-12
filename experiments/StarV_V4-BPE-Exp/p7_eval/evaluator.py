"""P7 Independent LM Evaluation on disjoint P3 test split for StarV_V4-BPE-Exp."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from p2_corpus.isolation import EXP_ROOT, REPO_ROOT, load_baseline_snapshot, verify_protected_checkpoints
from p6_lm.trainer import _pack_sequences
from tokenizer import StarVMultilingualCodeBPETokenizer

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_core.starv_llm import StarVLLM, StarVLLMConfig

DEFAULT_P6_REPORT = EXP_ROOT / "p6_lm" / "reports" / "p6_training_report.json"
DEFAULT_P3_TEST = EXP_ROOT / "p3_corpus" / "splits" / "test.jsonl"
DEFAULT_P7_DIR = EXP_ROOT / "p7_eval"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".p7_tmp_", suffix=".tmp", dir=str(path.parent))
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


def _evaluate_subset(
    model: StarVLLM,
    records: list[dict[str, Any]],
    tokenizer: StarVMultilingualCodeBPETokenizer,
    context_length: int,
    batch_size: int = 16,
) -> dict[str, Any]:
    blocks, used_recs, tok_count = _pack_sequences(records, tokenizer, context_length)
    utf8_bytes = sum(
        len(str(rec.get("text") or "").encode("utf-8", errors="strict"))
        for rec in records
        if isinstance(rec.get("text"), str) and str(rec.get("text")).strip()
    )
    if not blocks:
        return {
            "record_count": used_recs,
            "utf8_bytes": utf8_bytes,
            "packed_sequences": 0,
            "evaluated_tokens": 0,
            "cross_entropy_loss": None,
            "perplexity": None,
            "bits_per_byte": None,
            "status": "INSUFFICIENT_DATA",
        }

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
            total_nll += float(nll.item())
            total_tokens += int((y != -100).sum().item())

    avg_loss = total_nll / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    bpb = (total_nll / math.log(2.0)) / max(1, utf8_bytes)
    return {
        "record_count": used_recs,
        "utf8_bytes": utf8_bytes,
        "stream_tokens": tok_count,
        "packed_sequences": len(blocks),
        "evaluated_tokens": total_tokens,
        "cross_entropy_loss": round(avg_loss, 4),
        "perplexity": round(ppl, 4),
        "bits_per_byte": round(bpb, 4),
        "status": "EVALUATED",
    }


def _greedy_smoke_generate(
    model: StarVLLM,
    tokenizer: StarVMultilingualCodeBPETokenizer,
    prompt: str,
    max_new_tokens: int = 24,
) -> dict[str, Any]:
    ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    ctx_limit = int(model.config.context_length)
    ids = ids[-max(1, ctx_limit - max_new_tokens) :]
    eos_id = tokenizer.vocab["<EOS>"]
    pad_id = tokenizer.vocab["<PAD>"]
    generated: list[int] = []

    model.eval()
    with torch.no_grad():
        cur = torch.tensor([ids], dtype=torch.long)
        for _ in range(max_new_tokens):
            if cur.size(1) >= ctx_limit:
                cur = cur[:, -(ctx_limit - 1) :]
            logits = model(cur)[:, -1, :].clone()
            logits[:, pad_id] = -1e9
            next_id = int(torch.argmax(logits, dim=-1).item())
            if next_id == eos_id:
                break
            generated.append(next_id)
            cur = torch.cat([cur, torch.tensor([[next_id]], dtype=torch.long)], dim=1)

    continuation = tokenizer.decode(generated)
    return {
        "prompt": prompt,
        "generated_tokens": len(generated),
        "continuation": continuation,
        "non_empty": bool(continuation.strip()),
    }


@dataclass(frozen=True, slots=True)
class P7EvaluationResult:
    """Result returned by isolated P7 independent LM evaluation."""

    p7_decision: str
    checkpoint_status: str
    test_record_count: int
    test_overall_loss: Optional[float]
    test_overall_perplexity: Optional[float]
    test_bits_per_byte: Optional[float]
    untrained_loss_baseline: float
    loss_improved_over_baseline: bool
    report_path: Path


class P7Evaluator:
    """Independently evaluates the isolated P6 StarVLLM checkpoint on disjoint P3 test data."""

    def __init__(
        self,
        *,
        p6_report_path: Path = DEFAULT_P6_REPORT,
        p3_test_path: Path = DEFAULT_P3_TEST,
        output_dir: Path = DEFAULT_P7_DIR,
        repo_root: Path = REPO_ROOT,
    ) -> None:
        self.p6_report_path = Path(p6_report_path)
        self.p3_test_path = Path(p3_test_path)
        self.output_dir = Path(output_dir)
        self.repo_root = Path(repo_root)

    def evaluate(
        self,
        *,
        checkpoint_path: Optional[Path] = None,
        tokenizer_path: Optional[Path] = None,
    ) -> P7EvaluationResult:
        p6_meta: dict[str, Any] = {}
        if checkpoint_path is None:
            if not self.p6_report_path.is_file():
                raise FileNotFoundError(f"Missing P6 training report: {self.p6_report_path}")
            p6_meta = json.loads(self.p6_report_path.read_text(encoding="utf-8"))
            ckpt_path = Path(p6_meta["artifact"]["checkpoint_path"])
        else:
            ckpt_path = Path(checkpoint_path)

        if not ckpt_path.is_file():
            raise FileNotFoundError(f"P6 LM checkpoint not found: {ckpt_path}")

        bundle = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        tok_path = Path(tokenizer_path or bundle["tokenizer_path"])
        if not tok_path.is_file():
            raise FileNotFoundError(f"Tokenizer not found: {tok_path}")

        tokenizer = StarVMultilingualCodeBPETokenizer.load(tok_path)
        model_cfg = StarVLLMConfig(**bundle["config"])
        model = StarVLLM(model_cfg)
        model.load_state_dict(bundle["model_state_dict"])
        model.eval()

        test_records = [
            json.loads(line)
            for line in self.p3_test_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tamil_recs = [r for r in test_records if r.get("subcategory") == "tamil"]
        tanglish_recs = [r for r in test_records if r.get("subcategory") == "tanglish"]
        code_recs = [r for r in test_records if r.get("domain") == "code"]

        ctx_len = int(model_cfg.context_length)
        subsets = {
            "overall": _evaluate_subset(model, test_records, tokenizer, ctx_len),
            "tamil": _evaluate_subset(model, tamil_recs, tokenizer, ctx_len),
            "tanglish": _evaluate_subset(model, tanglish_recs, tokenizer, ctx_len),
            "code": _evaluate_subset(model, code_recs, tokenizer, ctx_len),
        }

        smoke_prompts = [
            "HTTP cookies store session data",
            "தமிழ் இலக்கணம்",
            "Python virtual environment setup",
            "def is_prime(n):",
        ]
        smoke_samples = [
            _greedy_smoke_generate(model, tokenizer, p, max_new_tokens=16)
            for p in smoke_prompts
        ]

        untrained_baseline = round(math.log(model_cfg.vocab_size), 4)
        overall_loss = subsets["overall"]["cross_entropy_loss"]
        overall_ppl = subsets["overall"]["perplexity"]
        overall_bpb = subsets["overall"]["bits_per_byte"]

        improved = (
            overall_loss is not None
            and math.isfinite(overall_loss)
            and overall_loss < untrained_baseline
        )
        ckpt_status = str(bundle.get("status", p6_meta.get("status", "UNKNOWN")))
        if ckpt_status == "PRODUCTION_P6_TRAINED" and improved:
            decision = "PASS_P7_INDEPENDENT_EVAL_COMPLETE"
        elif improved:
            decision = "EVALUATED_PILOT_IMPROVED_OVER_BASELINE"
        else:
            decision = "FAIL_NO_IMPROVEMENT"

        checkpoint_digests = verify_protected_checkpoints(repo_root=self.repo_root)
        baseline = load_baseline_snapshot()
        ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

        payload = {
            "experiment": "StarV_V4-BPE-Exp",
            "phase": "P7_Independent_LM_Evaluation",
            "generated_at": _now_iso(),
            "p7_decision": decision,
            "checkpoint_status": ckpt_status,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "tokenizer_path": str(tok_path),
            "test_split_path": str(self.p3_test_path),
            "untrained_cross_entropy_baseline": untrained_baseline,
            "loss_improved_over_baseline": improved,
            "subsets": subsets,
            "generation_smoke_samples": smoke_samples,
            "protected_integrity": {
                **checkpoint_digests,
                "baseline_960_count": baseline.record_count,
                "production_models_modified": False,
            },
        }
        report_path = self.output_dir / "reports" / "p7_evaluation_report.json"
        _atomic_write_json(report_path, payload)

        return P7EvaluationResult(
            p7_decision=decision,
            checkpoint_status=ckpt_status,
            test_record_count=len(test_records),
            test_overall_loss=overall_loss,
            test_overall_perplexity=overall_ppl,
            test_bits_per_byte=overall_bpb,
            untrained_loss_baseline=untrained_baseline,
            loss_improved_over_baseline=improved,
            report_path=report_path,
        )


def run_p7_evaluation(
    *,
    checkpoint_path: Optional[Path] = None,
    tokenizer_path: Optional[Path] = None,
) -> P7EvaluationResult:
    return P7Evaluator().evaluate(
        checkpoint_path=checkpoint_path,
        tokenizer_path=tokenizer_path,
    )
