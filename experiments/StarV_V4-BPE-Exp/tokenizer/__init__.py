"""Isolated Phase B / P4-P5 script-aware BPE tokenizer and evaluator for StarV_V4-BPE-Exp."""

from .bpe_tokenizer import SPECIAL_TOKENS, StarVMultilingualCodeBPETokenizer
from .evaluator import (
    P1_THRESHOLDS,
    compare_existing_tokenizers_baseline,
    evaluate_against_thresholds,
    evaluate_tokenizer_on_p3_splits,
    measure_subset_metrics,
)

__all__ = [
    "P1_THRESHOLDS",
    "SPECIAL_TOKENS",
    "StarVMultilingualCodeBPETokenizer",
    "compare_existing_tokenizers_baseline",
    "evaluate_against_thresholds",
    "evaluate_tokenizer_on_p3_splits",
    "measure_subset_metrics",
]
