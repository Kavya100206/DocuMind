"""
Retrieval evaluation metrics for DocuMind.

All formulas use binary chunk relevance derived from verbatim gold spans
via token overlap >= 0.70 (never chunk IDs).

Definitions:
- Token overlap: |tokens(span) & tokens(chunk)| / |tokens(span)|
- A chunk is relevant to a span iff overlap >= 0.70.
- A chunk is relevant to a query iff it is relevant to >= 1 of the query's spans.
- recall@k (fractional): fraction of the query's spans covered by >= 1 chunk in top k.
- recall@k (strict):     1.0 iff ALL spans of the query are covered in top k, else 0.0.
- precision@k:           (# relevant chunks in top k) / k.
- MRR:                   mean of 1 / rank(first relevant chunk) across queries (0 if none).
- nDCG@10 (binary):      DCG@10 / IDCG@10 with rel in {0, 1} and IDCG computed from
                         total_relevant = min(10, # relevant chunks in the document).
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

TOKEN_RE = re.compile(r"[a-zA-Z0-9\u20b9]+")
DEFAULT_OVERLAP_THRESHOLD = 0.70


def tokenize(text: str) -> Set[str]:
    """Lowercase alphanumeric + rupee-sign token set."""
    return set(TOKEN_RE.findall((text or "").lower()))


def span_overlap(span_text: str, chunk_text: str) -> float:
    """Fraction of unique span tokens that appear in the chunk."""
    st = tokenize(span_text)
    if not st:
        return 0.0
    ct = tokenize(chunk_text)
    return len(st & ct) / len(st)


def matched_span_indices(
    chunk_text: str,
    span_texts: Sequence[str],
    threshold: float = DEFAULT_OVERLAP_THRESHOLD,
) -> Set[int]:
    """Return indices of gold spans covered by chunk_text at >= threshold overlap."""
    return {
        idx
        for idx, sp in enumerate(span_texts)
        if span_overlap(sp, chunk_text) >= threshold
    }


def recall_at_k_fractional(
    retrieved_span_hits: Sequence[Set[int]],
    num_spans: int,
    k: int,
) -> float:
    """Fraction of gold spans covered by at least one chunk in the top k."""
    if num_spans <= 0 or k <= 0:
        return 0.0
    covered: Set[int] = set()
    for hits in retrieved_span_hits[:k]:
        covered.update(hits)
    return len(covered) / num_spans


def recall_at_k_strict(
    retrieved_span_hits: Sequence[Set[int]],
    num_spans: int,
    k: int,
) -> float:
    """1.0 iff all gold spans are covered by the top k chunks, else 0.0."""
    if num_spans <= 0 or k <= 0:
        return 0.0
    covered: Set[int] = set()
    for hits in retrieved_span_hits[:k]:
        covered.update(hits)
    return 1.0 if len(covered) == num_spans else 0.0


def precision_at_k(retrieved_rel: Sequence[int], k: int) -> float:
    """Fraction of top-k slots occupied by relevant chunks."""
    if k <= 0:
        return 0.0
    return sum(1 for r in retrieved_rel[:k] if r > 0) / k


def reciprocal_rank(retrieved_rel: Sequence[int]) -> float:
    """1 / (1-indexed rank of first relevant chunk), or 0.0 if none."""
    for idx, r in enumerate(retrieved_rel, start=1):
        if r > 0:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(
    retrieved_rel: Sequence[int],
    k: int = 10,
    total_relevant: Optional[int] = None,
) -> float:
    """Binary-relevance nDCG@k using corpus total_relevant for IDCG when provided."""
    if k <= 0:
        return 0.0
    dcg = 0.0
    for idx, r in enumerate(retrieved_rel[:k], start=1):
        if r > 0:
            dcg += 1.0 / math.log2(idx + 1)

    if total_relevant is None:
        ideal_hits = min(k, sum(1 for r in retrieved_rel if r > 0))
    else:
        ideal_hits = min(k, total_relevant)

    if ideal_hits <= 0:
        return 0.0

    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg


def evaluate_query_ranking(
    retrieved_texts: Sequence[str],
    span_texts: Sequence[str],
    total_relevant_in_doc: Optional[int] = None,
    threshold: float = DEFAULT_OVERLAP_THRESHOLD,
) -> Dict[str, float]:
    """Compute all retrieval metrics for a single answerable query."""
    hits_per_chunk = [
        matched_span_indices(text, span_texts, threshold=threshold)
        for text in retrieved_texts
    ]
    rel = [1 if h else 0 for h in hits_per_chunk]
    n_spans = len(span_texts)

    out: Dict[str, float] = {}
    for k in (1, 3, 5, 10):
        out[f"recall@{k}"] = recall_at_k_fractional(hits_per_chunk, n_spans, k)
        out[f"recall_strict@{k}"] = recall_at_k_strict(hits_per_chunk, n_spans, k)
    for k in (3, 5):
        out[f"precision@{k}"] = precision_at_k(rel, k)
    out["mrr"] = reciprocal_rank(rel)
    out["ndcg@10"] = ndcg_at_k(rel, k=10, total_relevant=total_relevant_in_doc)
    return out


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Percentile bootstrap CI -> (mean, ci_low, ci_high)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return float(arr.mean()), lo, hi


def paired_bootstrap_diff(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Paired bootstrap for diff = mean(b) - mean(a).

    Returns mean_diff, ci_low, ci_high, p_value (two-sided percentile bootstrap),
    and significant (1.0 if 0 lies outside the 95% CI, else 0.0).
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Paired bootstrap inputs must be non-empty and same length.")
    diffs = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    p_le = float(np.mean(boot_means <= 0.0))
    p_ge = float(np.mean(boot_means >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "mean_diff": float(diffs.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "p_value": p_two,
        "significant": bool(lo > 0.0 or hi < 0.0),
    }


def refusal_metrics(
    is_unanswerable: Sequence[bool],
    was_refused: Sequence[bool],
) -> Dict[str, float]:
    """
    Compute refusal confusion counts, refusal rate/recall, precision, and false refusal rate.
    Positive class = unanswerable query refused by gate.
    """
    if len(is_unanswerable) != len(was_refused):
        raise ValueError("Input lengths must match.")
    tp = sum(1 for u, r in zip(is_unanswerable, was_refused) if u and r)
    fn = sum(1 for u, r in zip(is_unanswerable, was_refused) if u and not r)
    fp = sum(1 for u, r in zip(is_unanswerable, was_refused) if not u and r)
    tn = sum(1 for u, r in zip(is_unanswerable, was_refused) if not u and not r)
    n_unans = tp + fn
    n_ans = fp + tn
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "refusal_rate": tp / n_unans if n_unans else 0.0,
        "refusal_recall": tp / n_unans if n_unans else 0.0,
        "refusal_precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "false_refusal_rate": fp / n_ans if n_ans else 0.0,
    }
