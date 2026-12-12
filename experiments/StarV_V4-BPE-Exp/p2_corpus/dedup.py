"""Exact and near-duplicate reviewer isolating P2 corpus from the 960 baseline."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True, slots=True)
class DuplicateCheckResult:
    """Outcome of exact-hash and near-duplicate comparison."""

    is_exact_duplicate: bool
    duplicate_scope: Optional[str]
    near_duplicate_score: float
    nearest_record_id: Optional[str]
    is_near_duplicate_warning: bool


def _token_shingles(text: str, k: int = 2) -> frozenset[tuple[str, ...]]:
    tokens = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
    if not tokens:
        return frozenset()
    if len(tokens) < k:
        return frozenset({tuple(tokens)})
    return frozenset(tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1))


@dataclass
class DuplicateReviewer:
    """Tracks immutable 960-baseline hashes and P2 candidate hashes/shingles."""

    baseline_hashes: frozenset[str] = frozenset()
    near_duplicate_threshold: float = 0.85
    seen_p2_hashes: dict[str, str] = field(default_factory=dict)
    _shingles_by_id: dict[str, frozenset[tuple[str, ...]]] = field(default_factory=dict)

    def check_and_register(
        self,
        record_id: str,
        sha256_raw: str,
        text: str,
        *,
        register_on_accept: bool = True,
    ) -> DuplicateCheckResult:
        if sha256_raw in self.baseline_hashes:
            return DuplicateCheckResult(
                is_exact_duplicate=True,
                duplicate_scope="immutable_960_baseline",
                near_duplicate_score=1.0,
                nearest_record_id=None,
                is_near_duplicate_warning=True,
            )

        if sha256_raw in self.seen_p2_hashes:
            return DuplicateCheckResult(
                is_exact_duplicate=True,
                duplicate_scope="p2_staged_corpus",
                near_duplicate_score=1.0,
                nearest_record_id=self.seen_p2_hashes[sha256_raw],
                is_near_duplicate_warning=True,
            )

        candidate_shingles = _token_shingles(text)
        best_score = 0.0
        best_id: str | None = None
        if candidate_shingles:
            for existing_id, existing_shingles in self._shingles_by_id.items():
                if not existing_shingles:
                    continue
                union = len(candidate_shingles | existing_shingles)
                if union == 0:
                    continue
                score = len(candidate_shingles & existing_shingles) / union
                if score > best_score:
                    best_score = score
                    best_id = existing_id

        is_near = best_score >= self.near_duplicate_threshold
        if register_on_accept:
            self.seen_p2_hashes[sha256_raw] = record_id
            if candidate_shingles:
                self._shingles_by_id[record_id] = candidate_shingles

        return DuplicateCheckResult(
            is_exact_duplicate=False,
            duplicate_scope=None,
            near_duplicate_score=round(best_score, 4),
            nearest_record_id=best_id if best_score > 0 else None,
            is_near_duplicate_warning=is_near,
        )
