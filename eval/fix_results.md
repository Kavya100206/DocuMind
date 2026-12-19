# Candidate-k Override Experiment (`eval/run_fix.py`)

## Method & Safety
- **Corpus: 4 docs, 331 pages (323 non-empty), 3395 chunks** (isolated `eval/index/`, `data/` untouched).
- **Frozen gold set verified before and after:** `SHA-256 = ddcf5b1b9e175bb24837e2731ee0f027494ee3285dab27c4375b162e55edd167` (unchanged).
- **Runtime monkeypatch only:** Overrode `faiss_service.search(..., k=candidate_k)` inside `eval/run_fix.py` (`candidate_k` ∈ `{40, 200, 1000}`). No project code or default setting was changed.
- **Warmup:** 5 full warmup passes across embedding model, FAISS index, and cross-encoder reranker ran *before* timing began. Latency is reported after warmup (note: Apple MPS GPU scheduling still adds minor jitter, so compare relative order rather than single milliseconds).
- **Baseline `semantic_only` cap check:** **YES** — `eval/run_eval.py:111` called `faiss_service.search(query_text=query, k=40)`, matching `app/services/retrieval_service.py:273` (`search_chunks()`).
- **Additional code finding:** In `app/services/retrieval_service.py:492-493`, `search_chunks_fast()` executes `search_k = 40 if k <= 10 else k`. When `eval/run_eval.py` passed `k=settings.TOP_K_RESULTS=20`, `hybrid_no_rerank` actually fetched only **20** global FAISS candidates instead of 40! Below, `k=40` forces true apples-to-apples `candidate_k=40`, and `hybrid_no_rerank_orig_k20` preserves the exact unpatched Stage 4 baseline.
- **`R@10*` note:** `reranker_service.rerank()` returns at most `RERANKER_TOP_N=8` chunks, so `R@10*` for `hybrid_rerank` is capped at 8 results at every `candidate_k`.

## Headline: RBI Annual Report Only
*Corpus: 4 docs, 331 pages (323 non-empty), 3395 chunks | 3,319 chunks, 318 pages, N=24*

| Config | `cand_k` | N | Avg Ret | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_only` | all_doc | 24 | 20.0 | 0.521 | 0.750 | 0.792 | 0.917 | 0.750 | 0.444 | 0.400 | 0.683 | 0.584 | 50.6 |
| `hybrid_no_rerank_orig_k20` | 20 (orig) | 24 | 20.0 | 0.562 | 0.729 | 0.771 | 0.771 | 0.750 | 0.431 | 0.367 | 0.689 | 0.480 | 24.6 |
| `semantic_only_k40` | 40 | 24 | 40.0 | 0.417 | 0.521 | 0.688 | 0.729 | 0.667 | 0.319 | 0.275 | 0.542 | 0.390 | 6.4 |
| `semantic_only_k200` | 200 | 24 | 199.8 | 0.417 | 0.521 | 0.688 | 0.729 | 0.667 | 0.319 | 0.275 | 0.543 | 0.390 | 7.0 |
| `semantic_only_k1000` | 1000 | 24 | 998.1 | 0.417 | 0.521 | 0.688 | 0.729 | 0.667 | 0.319 | 0.275 | 0.543 | 0.390 | 9.8 |
| `hybrid_no_rerank_k40` | 40 | 24 | 40.0 | 0.625 | 0.833 | 0.854 | 0.875 | 0.833 | 0.500 | 0.408 | 0.764 | 0.587 | 7.3 |
| `hybrid_no_rerank_k200` | 200 | 24 | 199.8 | 0.646 | 0.875 | 0.896 | 0.896 | 0.875 | 0.542 | 0.442 | 0.771 | 0.648 | 12.2 |
| `hybrid_no_rerank_k1000` | 1000 | 24 | 998.1 | 0.625 | 0.896 | 0.917 | 0.938 | 0.917 | 0.528 | 0.450 | 0.785 | 0.650 | 35.5 |
| `hybrid_rerank_k40` | 40 | 24 | 8.0 | 0.562 | 0.771 | 0.854 | 0.875* | 0.833 | 0.500 | 0.408 | 0.740 | 0.560 | 105.1 |
| `hybrid_rerank_k200` | 200 | 24 | 8.0 | 0.562 | 0.771 | 0.854 | 0.854* | 0.833 | 0.556 | 0.467 | 0.740 | 0.611 | 80.5 |
| `hybrid_rerank_k1000` | 1000 | 24 | 8.0 | 0.562 | 0.792 | 0.875 | 0.896* | 0.833 | 0.556 | 0.458 | 0.748 | 0.617 | 97.1 |

## Overall (All 4 Documents)
*Corpus: 4 docs, 331 pages (323 non-empty), 3395 chunks | All 4 docs, N=48*

| Config | `cand_k` | N | Avg Ret | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_only` | all_doc | 48 | 20.0 | 0.531 | 0.740 | 0.844 | 0.906 | 0.812 | 0.410 | 0.354 | 0.697 | 0.647 | 25.4 |
| `hybrid_no_rerank_orig_k20` | 20 (orig) | 48 | 13.9 | 0.490 | 0.740 | 0.802 | 0.802 | 0.792 | 0.403 | 0.321 | 0.642 | 0.543 | 20.4 |
| `semantic_only_k40` | 40 | 48 | 24.8 | 0.469 | 0.667 | 0.771 | 0.792 | 0.750 | 0.340 | 0.262 | 0.602 | 0.503 | 6.1 |
| `semantic_only_k200` | 200 | 48 | 106.8 | 0.469 | 0.708 | 0.833 | 0.854 | 0.812 | 0.354 | 0.275 | 0.623 | 0.535 | 6.5 |
| `semantic_only_k1000` | 1000 | 48 | 508.0 | 0.469 | 0.708 | 0.833 | 0.854 | 0.812 | 0.354 | 0.275 | 0.623 | 0.535 | 8.5 |
| `hybrid_no_rerank_k40` | 40 | 48 | 24.8 | 0.531 | 0.802 | 0.854 | 0.865 | 0.833 | 0.437 | 0.350 | 0.693 | 0.604 | 6.6 |
| `hybrid_no_rerank_k200` | 200 | 48 | 106.8 | 0.604 | 0.885 | 0.938 | 0.938 | 0.917 | 0.479 | 0.379 | 0.759 | 0.696 | 9.6 |
| `hybrid_no_rerank_k1000` | 1000 | 48 | 508.0 | 0.594 | 0.896 | 0.948 | 0.958 | 0.938 | 0.472 | 0.383 | 0.766 | 0.697 | 21.5 |
| `hybrid_rerank_k40` | 40 | 48 | 7.1 | 0.521 | 0.771 | 0.854 | 0.865* | 0.833 | 0.437 | 0.346 | 0.688 | 0.603 | 101.2 |
| `hybrid_rerank_k200` | 200 | 48 | 7.6 | 0.542 | 0.812 | 0.917 | 0.917* | 0.896 | 0.479 | 0.387 | 0.725 | 0.671 | 81.5 |
| `hybrid_rerank_k1000` | 1000 | 48 | 7.8 | 0.542 | 0.823 | 0.927 | 0.938* | 0.896 | 0.479 | 0.383 | 0.729 | 0.674 | 83.3 |

## 3 Small Documents Combined
*Corpus: 4 docs, 331 pages (323 non-empty), 3395 chunks | batch28 (30c) + orbitmind (22c) + anomaly2_b (24c), N=24*

| Config | `cand_k` | N | Avg Ret | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_only` | all_doc | 24 | 20.0 | 0.542 | 0.729 | 0.896 | 0.896 | 0.875 | 0.375 | 0.308 | 0.711 | 0.710 | 0.3 |
| `hybrid_no_rerank_orig_k20` | 20 (orig) | 24 | 7.8 | 0.417 | 0.750 | 0.833 | 0.833 | 0.833 | 0.375 | 0.275 | 0.595 | 0.605 | 16.3 |
| `semantic_only_k40` | 40 | 24 | 9.7 | 0.521 | 0.812 | 0.854 | 0.854 | 0.833 | 0.361 | 0.250 | 0.661 | 0.616 | 5.7 |
| `semantic_only_k200` | 200 | 24 | 13.8 | 0.521 | 0.896 | 0.979 | 0.979 | 0.958 | 0.389 | 0.275 | 0.704 | 0.679 | 6.1 |
| `semantic_only_k1000` | 1000 | 24 | 18.0 | 0.521 | 0.896 | 0.979 | 0.979 | 0.958 | 0.389 | 0.275 | 0.704 | 0.679 | 7.2 |
| `hybrid_no_rerank_k40` | 40 | 24 | 9.7 | 0.438 | 0.771 | 0.854 | 0.854 | 0.833 | 0.375 | 0.292 | 0.623 | 0.620 | 6.0 |
| `hybrid_no_rerank_k200` | 200 | 24 | 13.8 | 0.562 | 0.896 | 0.979 | 0.979 | 0.958 | 0.417 | 0.317 | 0.748 | 0.745 | 6.9 |
| `hybrid_no_rerank_k1000` | 1000 | 24 | 18.0 | 0.562 | 0.896 | 0.979 | 0.979 | 0.958 | 0.417 | 0.317 | 0.748 | 0.745 | 7.5 |
| `hybrid_rerank_k40` | 40 | 24 | 6.2 | 0.479 | 0.771 | 0.854 | 0.854* | 0.833 | 0.375 | 0.283 | 0.637 | 0.646 | 97.2 |
| `hybrid_rerank_k200` | 200 | 24 | 7.2 | 0.521 | 0.854 | 0.979 | 0.979* | 0.958 | 0.403 | 0.308 | 0.710 | 0.732 | 82.4 |
| `hybrid_rerank_k1000` | 1000 | 24 | 7.5 | 0.521 | 0.854 | 0.979 | 0.979* | 0.958 | 0.403 | 0.308 | 0.710 | 0.732 | 69.5 |

## Per-Document Breakdown (Small Documents)
### `batch28_curriculum` (1 pages, 30 chunks)

| Config | Avg Ret | R@1 | R@5 | R@10* | R@5 strict | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_only` | 20.0 | 0.650 | 0.900 | 0.900 | 0.900 | 0.440 | 0.775 | 0.724 | 0.4 |
| `semantic_only_k40` | 12.2 | 0.800 | 1.000 | 1.000 | 1.000 | 0.340 | 0.883 | 0.723 | 5.7 |
| `semantic_only_k200` | 18.7 | 0.800 | 1.000 | 1.000 | 1.000 | 0.340 | 0.883 | 0.723 | 6.3 |
| `semantic_only_k1000` | 24.5 | 0.800 | 1.000 | 1.000 | 1.000 | 0.340 | 0.883 | 0.723 | 7.8 |
| `hybrid_no_rerank_k40` | 12.2 | 0.600 | 1.000 | 1.000 | 1.000 | 0.440 | 0.750 | 0.692 | 6.2 |
| `hybrid_no_rerank_k200` | 18.7 | 0.600 | 1.000 | 1.000 | 1.000 | 0.440 | 0.750 | 0.692 | 7.4 |
| `hybrid_no_rerank_k1000` | 24.5 | 0.600 | 1.000 | 1.000 | 1.000 | 0.440 | 0.750 | 0.692 | 8.0 |
| `hybrid_rerank_k40` | 7.1 | 0.600 | 1.000 | 1.000* | 1.000 | 0.420 | 0.767 | 0.744 | 99.1 |
| `hybrid_rerank_k200` | 8.0 | 0.600 | 1.000 | 1.000* | 1.000 | 0.420 | 0.767 | 0.744 | 69.4 |
| `hybrid_rerank_k1000` | 8.0 | 0.600 | 1.000 | 1.000* | 1.000 | 0.420 | 0.767 | 0.744 | 64.5 |

### `orbitmind_proposal` (6 pages, 22 chunks)

| Config | Avg Ret | R@1 | R@5 | R@10* | R@5 strict | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_only` | 20.0 | 0.625 | 1.000 | 1.000 | 1.000 | 0.250 | 0.750 | 0.812 | 0.4 |
| `semantic_only_k40` | 9.0 | 0.375 | 0.750 | 0.750 | 0.750 | 0.200 | 0.521 | 0.569 | 5.7 |
| `semantic_only_k200` | 11.6 | 0.375 | 1.000 | 1.000 | 1.000 | 0.250 | 0.608 | 0.696 | 5.9 |
| `semantic_only_k1000` | 14.5 | 0.375 | 1.000 | 1.000 | 1.000 | 0.250 | 0.608 | 0.696 | 6.7 |
| `hybrid_no_rerank_k40` | 9.0 | 0.375 | 0.750 | 0.750 | 0.750 | 0.200 | 0.562 | 0.612 | 5.9 |
| `hybrid_no_rerank_k200` | 11.6 | 0.625 | 1.000 | 1.000 | 1.000 | 0.250 | 0.812 | 0.862 | 6.8 |
| `hybrid_no_rerank_k1000` | 14.5 | 0.625 | 1.000 | 1.000 | 1.000 | 0.250 | 0.812 | 0.862 | 7.4 |
| `hybrid_rerank_k40` | 5.9 | 0.375 | 0.750 | 0.750* | 0.750 | 0.200 | 0.521 | 0.579 | 96.4 |
| `hybrid_rerank_k200` | 6.9 | 0.500 | 1.000 | 1.000* | 1.000 | 0.250 | 0.698 | 0.774 | 85.5 |
| `hybrid_rerank_k1000` | 7.2 | 0.500 | 1.000 | 1.000* | 1.000 | 0.250 | 0.698 | 0.774 | 68.7 |

### `anomaly2_b` (6 pages, 24 chunks)

| Config | Avg Ret | R@1 | R@5 | R@10* | R@5 strict | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_only` | 20.0 | 0.250 | 0.750 | 0.750 | 0.667 | 0.167 | 0.552 | 0.551 | 0.2 |
| `semantic_only_k40` | 6.3 | 0.250 | 0.750 | 0.750 | 0.667 | 0.167 | 0.478 | 0.500 | 5.7 |
| `semantic_only_k200` | 8.7 | 0.250 | 0.917 | 0.917 | 0.833 | 0.200 | 0.533 | 0.583 | 5.8 |
| `semantic_only_k1000` | 11.8 | 0.250 | 0.917 | 0.917 | 0.833 | 0.200 | 0.533 | 0.583 | 6.8 |
| `hybrid_no_rerank_k40` | 6.3 | 0.250 | 0.750 | 0.750 | 0.667 | 0.167 | 0.492 | 0.510 | 5.9 |
| `hybrid_no_rerank_k200` | 8.7 | 0.417 | 0.917 | 0.917 | 0.833 | 0.200 | 0.658 | 0.677 | 6.3 |
| `hybrid_no_rerank_k1000` | 11.8 | 0.417 | 0.917 | 0.917 | 0.833 | 0.200 | 0.658 | 0.677 | 6.8 |
| `hybrid_rerank_k40` | 5.3 | 0.417 | 0.750 | 0.750* | 0.667 | 0.167 | 0.575 | 0.572 | 95.3 |
| `hybrid_rerank_k200` | 6.2 | 0.417 | 0.917 | 0.917* | 0.833 | 0.200 | 0.631 | 0.655 | 99.8 |
| `hybrid_rerank_k1000` | 7.2 | 0.417 | 0.917 | 0.917* | 0.833 | 0.200 | 0.631 | 0.655 | 79.0 |

## Paired Bootstrap Significance Tests (10,000 resamples, seed=42)
Difference = `second - first`. Plainly marked **not significant** when 95% CI spans 0.

| Comparison (`second - first`) | Scope | Metric | Mean Diff | 95% CI | Two-sided p | Significant (α=0.05)? |
|---|---|---|---:|---|---:|---|
| semantic_only_k200 - semantic_only_k40 | RBI (N=24) | `recall@5` | +0.000 | [+0.000, +0.000] | 1.0000 | **No (not significant)** |
| semantic_only_k200 - semantic_only_k40 | RBI (N=24) | `mrr` | +0.000 | [+0.000, +0.001] | 0.7290 | **No (not significant)** |
| semantic_only_k200 - semantic_only_k40 | RBI (N=24) | `ndcg@10` | +0.000 | [+0.000, +0.000] | 1.0000 | **No (not significant)** |
| semantic_only_k1000 - semantic_only_k40 | RBI (N=24) | `recall@5` | +0.000 | [+0.000, +0.000] | 1.0000 | **No (not significant)** |
| semantic_only_k1000 - semantic_only_k40 | RBI (N=24) | `mrr` | +0.000 | [+0.000, +0.001] | 0.2546 | **No (not significant)** |
| semantic_only_k1000 - semantic_only_k40 | RBI (N=24) | `ndcg@10` | +0.000 | [+0.000, +0.000] | 1.0000 | **No (not significant)** |
| semantic_only_k200 - semantic_only_k40 | Small3 (N=24) | `recall@5` | +0.125 | [+0.000, +0.250] | 0.0760 | **No (not significant)** |
| semantic_only_k200 - semantic_only_k40 | Small3 (N=24) | `mrr` | +0.043 | [+0.000, +0.097] | 0.0760 | **No (not significant)** |
| semantic_only_k200 - semantic_only_k40 | Small3 (N=24) | `ndcg@10` | +0.063 | [+0.000, +0.137] | 0.0760 | **No (not significant)** |
| semantic_only_k1000 - semantic_only_k40 | Small3 (N=24) | `recall@5` | +0.125 | [+0.000, +0.250] | 0.0760 | **No (not significant)** |
| semantic_only_k1000 - semantic_only_k40 | Small3 (N=24) | `mrr` | +0.043 | [+0.000, +0.097] | 0.0760 | **No (not significant)** |
| semantic_only_k1000 - semantic_only_k40 | Small3 (N=24) | `ndcg@10` | +0.063 | [+0.000, +0.137] | 0.0760 | **No (not significant)** |
| hybrid_no_rerank_k200 - hybrid_no_rerank_k40 | RBI (N=24) | `recall@5` | +0.042 | [+0.000, +0.125] | 0.7290 | **No (not significant)** |
| hybrid_no_rerank_k200 - hybrid_no_rerank_k40 | RBI (N=24) | `mrr` | +0.007 | [-0.028, +0.056] | 0.9770 | **No (not significant)** |
| hybrid_no_rerank_k200 - hybrid_no_rerank_k40 | RBI (N=24) | `ndcg@10` | +0.060 | [-0.002, +0.136] | 0.0604 | **No (not significant)** |
| hybrid_no_rerank_k1000 - hybrid_no_rerank_k40 | RBI (N=24) | `recall@5` | +0.062 | [-0.042, +0.208] | 0.4164 | **No (not significant)** |
| hybrid_no_rerank_k1000 - hybrid_no_rerank_k40 | RBI (N=24) | `mrr` | +0.021 | [-0.028, +0.083] | 0.5878 | **No (not significant)** |
| hybrid_no_rerank_k1000 - hybrid_no_rerank_k40 | RBI (N=24) | `ndcg@10` | +0.063 | [-0.008, +0.140] | 0.0858 | **No (not significant)** |
| hybrid_no_rerank_k200 - hybrid_no_rerank_k40 | Small3 (N=24) | `recall@5` | +0.125 | [+0.000, +0.250] | 0.0760 | **No (not significant)** |
| hybrid_no_rerank_k200 - hybrid_no_rerank_k40 | Small3 (N=24) | `mrr` | +0.125 | [+0.000, +0.250] | 0.0760 | **No (not significant)** |
| hybrid_no_rerank_k200 - hybrid_no_rerank_k40 | Small3 (N=24) | `ndcg@10` | +0.125 | [+0.001, +0.252] | 0.0486 | Yes |
| hybrid_no_rerank_k1000 - hybrid_no_rerank_k40 | Small3 (N=24) | `recall@5` | +0.125 | [+0.000, +0.250] | 0.0760 | **No (not significant)** |
| hybrid_no_rerank_k1000 - hybrid_no_rerank_k40 | Small3 (N=24) | `mrr` | +0.125 | [+0.000, +0.250] | 0.0760 | **No (not significant)** |
| hybrid_no_rerank_k1000 - hybrid_no_rerank_k40 | Small3 (N=24) | `ndcg@10` | +0.125 | [+0.001, +0.252] | 0.0486 | Yes |
| hybrid_rerank_k200 - hybrid_rerank_k40 | RBI (N=24) | `recall@5` | +0.000 | [+0.000, +0.000] | 1.0000 | **No (not significant)** |
| hybrid_rerank_k200 - hybrid_rerank_k40 | RBI (N=24) | `mrr` | +0.000 | [+0.000, +0.000] | 1.0000 | **No (not significant)** |
| hybrid_rerank_k200 - hybrid_rerank_k40 | RBI (N=24) | `ndcg@10` | +0.050 | [+0.007, +0.105] | 0.0132 | Yes |
| hybrid_rerank_k1000 - hybrid_rerank_k40 | RBI (N=24) | `recall@5` | +0.021 | [-0.062, +0.125] | 0.9378 | **No (not significant)** |
| hybrid_rerank_k1000 - hybrid_rerank_k40 | RBI (N=24) | `mrr` | +0.008 | [+0.000, +0.025] | 0.7246 | **No (not significant)** |
| hybrid_rerank_k1000 - hybrid_rerank_k40 | RBI (N=24) | `ndcg@10` | +0.057 | [+0.000, +0.125] | 0.0488 | Yes |
| hybrid_rerank_k200 - hybrid_rerank_k40 | Small3 (N=24) | `recall@5` | +0.125 | [+0.000, +0.250] | 0.0760 | **No (not significant)** |
| hybrid_rerank_k200 - hybrid_rerank_k40 | Small3 (N=24) | `mrr` | +0.073 | [-0.003, +0.177] | 0.0768 | **No (not significant)** |
| hybrid_rerank_k200 - hybrid_rerank_k40 | Small3 (N=24) | `ndcg@10` | +0.086 | [-0.003, +0.198] | 0.0760 | **No (not significant)** |
| hybrid_rerank_k1000 - hybrid_rerank_k40 | Small3 (N=24) | `recall@5` | +0.125 | [+0.000, +0.250] | 0.0760 | **No (not significant)** |
| hybrid_rerank_k1000 - hybrid_rerank_k40 | Small3 (N=24) | `mrr` | +0.073 | [-0.003, +0.177] | 0.0768 | **No (not significant)** |
| hybrid_rerank_k1000 - hybrid_rerank_k40 | Small3 (N=24) | `ndcg@10` | +0.086 | [-0.003, +0.198] | 0.0760 | **No (not significant)** |
| hybrid_no_rerank_orig_k20 - bm25_only | RBI (N=24) | `recall@5` | -0.021 | [-0.229, +0.188] | 0.9310 | **No (not significant)** |
| hybrid_no_rerank_orig_k20 - bm25_only | RBI (N=24) | `mrr` | +0.006 | [-0.196, +0.199] | 0.9256 | **No (not significant)** |
| hybrid_no_rerank_orig_k20 - bm25_only | RBI (N=24) | `ndcg@10` | -0.104 | [-0.249, +0.025] | 0.1266 | **No (not significant)** |
| hybrid_no_rerank_k40 - bm25_only | RBI (N=24) | `recall@5` | +0.062 | [-0.125, +0.229] | 0.5504 | **No (not significant)** |
| hybrid_no_rerank_k40 - bm25_only | RBI (N=24) | `mrr` | +0.081 | [-0.066, +0.216] | 0.2530 | **No (not significant)** |
| hybrid_no_rerank_k40 - bm25_only | RBI (N=24) | `ndcg@10` | +0.003 | [-0.109, +0.107] | 0.9112 | **No (not significant)** |
| hybrid_rerank_k40 - bm25_only | RBI (N=24) | `recall@5` | +0.062 | [-0.125, +0.229] | 0.5504 | **No (not significant)** |
| hybrid_rerank_k40 - bm25_only | RBI (N=24) | `mrr` | +0.057 | [-0.125, +0.232] | 0.5212 | **No (not significant)** |
| hybrid_rerank_k40 - bm25_only | RBI (N=24) | `ndcg@10` | -0.024 | [-0.141, +0.091] | 0.7092 | **No (not significant)** |

## Offline Refusal Gates (Gates #1, #2, #2.5; Gates #3/#4 & live `/api/ask` are VERIFY)

| Config | Unans Set | Refused / Total | Refusal Rate | Precision | False Refusals (Answerable) | Gate Breakdown (Unans) |
|---|---|---:|---:|---:|---:|---|
| `hybrid_no_rerank_orig_k20` | All (N=16) | 10/16 | 0.625 | 0.385 | 0.333 (16/48) | gate_2_5_topical_match:7, gate_2_confidence_floor:3, passed_offline_gates:6 |
| `hybrid_no_rerank_orig_k20` | Orig (N=10) | 8/10 | 0.800 | 0.333 | 0.333 (16/48) | gate_2_5_topical_match:5, gate_2_confidence_floor:3, passed_offline_gates:2 |
| `hybrid_no_rerank_orig_k20` | Near-miss (N=6) | 2/6 | 0.333 | 0.111 | 0.333 (16/48) | gate_2_5_topical_match:2, passed_offline_gates:4 |
| `hybrid_no_rerank_k40` | All (N=16) | 10/16 | 0.625 | 0.455 | 0.250 (12/48) | gate_2_5_topical_match:9, gate_2_confidence_floor:1, passed_offline_gates:6 |
| `hybrid_no_rerank_k40` | Orig (N=10) | 8/10 | 0.800 | 0.400 | 0.250 (12/48) | gate_2_5_topical_match:7, gate_2_confidence_floor:1, passed_offline_gates:2 |
| `hybrid_no_rerank_k40` | Near-miss (N=6) | 2/6 | 0.333 | 0.143 | 0.250 (12/48) | gate_2_5_topical_match:2, passed_offline_gates:4 |
| `hybrid_no_rerank_k200` | All (N=16) | 9/16 | 0.562 | 0.450 | 0.229 (11/48) | gate_2_5_topical_match:8, gate_2_confidence_floor:1, passed_offline_gates:7 |
| `hybrid_no_rerank_k200` | Orig (N=10) | 7/10 | 0.700 | 0.389 | 0.229 (11/48) | gate_2_5_topical_match:6, gate_2_confidence_floor:1, passed_offline_gates:3 |
| `hybrid_no_rerank_k200` | Near-miss (N=6) | 2/6 | 0.333 | 0.154 | 0.229 (11/48) | gate_2_5_topical_match:2, passed_offline_gates:4 |
| `hybrid_no_rerank_k1000` | All (N=16) | 9/16 | 0.562 | 0.450 | 0.229 (11/48) | gate_2_5_topical_match:8, gate_2_confidence_floor:1, passed_offline_gates:7 |
| `hybrid_no_rerank_k1000` | Orig (N=10) | 7/10 | 0.700 | 0.389 | 0.229 (11/48) | gate_2_5_topical_match:6, gate_2_confidence_floor:1, passed_offline_gates:3 |
| `hybrid_no_rerank_k1000` | Near-miss (N=6) | 2/6 | 0.333 | 0.154 | 0.229 (11/48) | gate_2_5_topical_match:2, passed_offline_gates:4 |
| `hybrid_rerank_k40` | All (N=16) | 11/16 | 0.688 | 0.393 | 0.354 (17/48) | gate_2_5_topical_match:7, gate_2_confidence_floor:4, passed_offline_gates:5 |
| `hybrid_rerank_k40` | Orig (N=10) | 9/10 | 0.900 | 0.346 | 0.354 (17/48) | gate_2_5_topical_match:5, gate_2_confidence_floor:4, passed_offline_gates:1 |
| `hybrid_rerank_k40` | Near-miss (N=6) | 2/6 | 0.333 | 0.105 | 0.354 (17/48) | gate_2_5_topical_match:2, passed_offline_gates:4 |
| `hybrid_rerank_k200` | All (N=16) | 10/16 | 0.625 | 0.435 | 0.271 (13/48) | gate_2_5_topical_match:7, gate_2_confidence_floor:3, passed_offline_gates:6 |
| `hybrid_rerank_k200` | Orig (N=10) | 8/10 | 0.800 | 0.381 | 0.271 (13/48) | gate_2_5_topical_match:5, gate_2_confidence_floor:3, passed_offline_gates:2 |
| `hybrid_rerank_k200` | Near-miss (N=6) | 2/6 | 0.333 | 0.133 | 0.271 (13/48) | gate_2_5_topical_match:2, passed_offline_gates:4 |
| `hybrid_rerank_k1000` | All (N=16) | 10/16 | 0.625 | 0.435 | 0.271 (13/48) | gate_2_5_topical_match:8, gate_2_confidence_floor:2, passed_offline_gates:6 |
| `hybrid_rerank_k1000` | Orig (N=10) | 8/10 | 0.800 | 0.381 | 0.271 (13/48) | gate_2_5_topical_match:6, gate_2_confidence_floor:2, passed_offline_gates:2 |
| `hybrid_rerank_k1000` | Near-miss (N=6) | 2/6 | 0.333 | 0.133 | 0.271 (13/48) | gate_2_5_topical_match:2, passed_offline_gates:4 |
