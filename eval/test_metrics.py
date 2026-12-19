"""
Unit tests for eval/metrics.py with hand-verified tiny examples.
"""

from __future__ import annotations

import math
import pytest

from eval import metrics


def test_hand_verified_single_span_example():
    """
    Tiny hand-verified ranking (5 chunks retrieved, 2 total relevant in doc):
      Rank 1: irrelevant  (0)
      Rank 2: relevant    (1)
      Rank 3: irrelevant  (0)
      Rank 4: relevant    (1)
      Rank 5: irrelevant  (0)

    Expected by hand:
      recall@1  = 0.0
      recall@3  = 1.0  (span covered by rank 2)
      recall@5  = 1.0
      recall@10 = 1.0
      precision@3 = 1/3
      precision@5 = 2/5 = 0.4
      MRR = 1/2 = 0.5
      DCG@10  = 1/log2(3) + 1/log2(5) = 0.63092975357 + 0.43067655807 = 1.06160631164
      IDCG@10 = 1/log2(2) + 1/log2(3) = 1.0 + 0.63092975357 = 1.63092975357
      nDCG@10 = DCG@10 / IDCG@10 = 0.65092092964...
    """
    spans = ["alpha beta gamma delta"]
    chunks = [
        "unrelated filler text",
        "alpha beta gamma delta extra",
        "more noise here",
        "alpha beta gamma delta again",
        "tail noise",
    ]
    res = metrics.evaluate_query_ranking(chunks, spans, total_relevant_in_doc=2)

    assert res["recall@1"] == pytest.approx(0.0)
    assert res["recall@3"] == pytest.approx(1.0)
    assert res["recall@5"] == pytest.approx(1.0)
    assert res["recall@10"] == pytest.approx(1.0)
    assert res["recall_strict@1"] == pytest.approx(0.0)
    assert res["recall_strict@3"] == pytest.approx(1.0)
    assert res["precision@3"] == pytest.approx(1.0 / 3.0)
    assert res["precision@5"] == pytest.approx(2.0 / 5.0)
    assert res["mrr"] == pytest.approx(0.5)

    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(5))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert res["ndcg@10"] == pytest.approx(expected_dcg / expected_idcg, rel=1e-9)


def test_hand_verified_multi_span_fractional_vs_strict():
    """
    2 gold spans:
      span 0 appears only at rank 2
      span 1 appears only at rank 4
    Total relevant chunks in doc = 2.
    """
    spans = ["red fox jumps", "blue whale swims"]
    chunks = [
        "nothing matches",
        "the red fox jumps quickly",
        "still nothing",
        "a blue whale swims deep",
    ]
    res = metrics.evaluate_query_ranking(chunks, spans, total_relevant_in_doc=2)

    # At k=1: 0/2 spans
    assert res["recall@1"] == pytest.approx(0.0)
    assert res["recall_strict@1"] == pytest.approx(0.0)
    # At k=3: span 0 covered, span 1 NOT covered -> fractional=0.5, strict=0.0
    assert res["recall@3"] == pytest.approx(0.5)
    assert res["recall_strict@3"] == pytest.approx(0.0)
    # At k=5: both covered -> fractional=1.0, strict=1.0
    assert res["recall@5"] == pytest.approx(1.0)
    assert res["recall_strict@5"] == pytest.approx(1.0)
    assert res["precision@3"] == pytest.approx(1.0 / 3.0)
    assert res["precision@5"] == pytest.approx(2.0 / 5.0)
    assert res["mrr"] == pytest.approx(0.5)


def test_overlap_threshold_boundary():
    # 10 unique tokens in span -> 7 match = 0.70 (relevant), 6 match = 0.60 (not relevant)
    span = "t1 t2 t3 t4 t5 t6 t7 t8 t9 t10"
    assert metrics.span_overlap(span, "t1 t2 t3 t4 t5 t6 t7") == pytest.approx(0.70)
    assert metrics.matched_span_indices("t1 t2 t3 t4 t5 t6 t7", [span]) == {0}
    assert metrics.matched_span_indices("t1 t2 t3 t4 t5 t6", [span]) == set()


def test_all_miss_and_ndcg_uses_corpus_total_relevant():
    res = metrics.evaluate_query_ranking(["miss1", "miss2"], ["foo bar baz"], total_relevant_in_doc=3)
    assert res["recall@1"] == 0.0
    assert res["recall@10"] == 0.0
    assert res["precision@3"] == 0.0
    assert res["mrr"] == 0.0
    assert res["ndcg@10"] == 0.0

    # If only 1 of 3 relevant chunks is retrieved at rank 1, nDCG@10 must be < 1.0
    partial = metrics.ndcg_at_k([1, 0, 0], k=10, total_relevant=3)
    expected_idcg = 1.0 + 1.0 / math.log2(3) + 1.0 / math.log2(4)
    assert partial == pytest.approx(1.0 / expected_idcg, rel=1e-9)
    assert partial < 1.0


def test_precision_divides_by_k_even_when_fewer_returned():
    # Reranker returns at most 8 chunks; precision@5 still divides by 5, etc.
    assert metrics.precision_at_k([1, 1], k=5) == pytest.approx(0.4)


def test_bootstrap_and_paired_bootstrap():
    # Constant array -> tight CI equal to mean
    mean, lo, hi = metrics.bootstrap_ci([0.8, 0.8, 0.8, 0.8], n_boot=500, seed=0)
    assert mean == pytest.approx(0.8)
    assert lo == pytest.approx(0.8)
    assert hi == pytest.approx(0.8)

    # Clear positive lift -> significant
    res_sig = metrics.paired_bootstrap_diff(
        [0.0] * 10,
        [1.0] * 10,
        n_boot=1000,
        seed=0,
    )
    assert res_sig["mean_diff"] == pytest.approx(1.0)
    assert res_sig["significant"] is True
    assert res_sig["p_value"] == pytest.approx(0.0)

    # Identical arrays -> not significant
    res_ns = metrics.paired_bootstrap_diff(
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        n_boot=1000,
        seed=0,
    )
    assert res_ns["mean_diff"] == pytest.approx(0.0)
    assert res_ns["significant"] is False


def test_refusal_metrics():
    # Unanswerable: [T, T, F, F], Refused: [T, F, T, F] -> tp=1, fn=1, fp=1, tn=1
    m = metrics.refusal_metrics([True, True, False, False], [True, False, True, False])
    assert m["tp"] == 1 and m["fn"] == 1 and m["fp"] == 1 and m["tn"] == 1
    assert m["refusal_rate"] == pytest.approx(0.5)
    assert m["refusal_recall"] == pytest.approx(0.5)
    assert m["refusal_precision"] == pytest.approx(0.5)
    assert m["false_refusal_rate"] == pytest.approx(0.5)
