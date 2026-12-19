# DocuMind Retrieval Evaluation Results

## Setup & Important Caveats
- **Corpus: 4 docs, 331 pages (323 non-empty), 3395 chunks** (fresh `eval/index/` built with current `chunk_by_sections`, `CHUNK_SIZE=600`, `CHUNK_OVERLAP=200`).
- **Deployed index note:** The existing `data/` index (untouched) holds 319 page-level chunks across 2 documents. These results measure the **current pipeline**, not the deployed `data/` index.
- **Direct retrieval calls (NOT `/api/ask` agent):** Evaluates `faiss_service.search`, `bm25_service.rerank_with_bm25`, `retrieval_service.search_chunks_fast`, and `retrieval_service.search_chunks` directly. The LangGraph agent in `/api/ask` routes `vector_search` to `search_chunks_fast` (no reranker) and only reranks on fallback.
- **Scoping & query:** Every query is scoped to its single `document_id` with `k=TOP_K_RESULTS=20` and uses the **raw query** (no LLM query rewriting).
- **Config 1 (`semantic_only`):** Calls `faiss_service.search(k=40)`, filters by `SIMILARITY_THRESHOLD=0.05` and `document_id`, using raw cosine similarity **before** `_apply_lexical_boost`.
- **Config 2 (`bm25_only`):** Runs `bm25_service.rerank_with_bm25` over **all chunks of the target `document_id`** (matching `agent_tools.keyword_search`), sorted strictly by `bm25_score` descending. Chosen over FAISS-shortlisted BM25 so it measures true standalone lexical retrieval.
- **Config 4 (`hybrid_rerank`) `recall@10` cap:** `reranker_service.rerank()` evaluates `MAX_CANDIDATES=10` and returns `RERANKER_TOP_N=8` chunks, so **`recall@10` for Config 4 is capped at 8 results**.
- **Small-document caveat:** `batch28_curriculum` (30 chunks), `orbitmind_proposal` (22 chunks), and `anomaly2_b` (24 chunks) make `recall@5` easy by construction. Treat **`rbi_annual_report` (3,319 chunks) as the headline benchmark**.
- **Gold set:** Frozen `eval/gold.jsonl` (48 answerable + 16 unanswerable = 64 queries; SHA-256 `ddcf5b1b9e175bb24837e2731ee0f027494ee3285dab27c4375b162e55edd167`). Hindi queries skipped (no Hindi document exists).

## Headline: RBI Annual Report Only
*Corpus: 4 docs, 331 pages (323 non-empty), 3395 chunks | RBI Annual Report (3,319 chunks, 318 pages, 24 answerable queries)*

| Config | N | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Semantic only (raw cosine, pre-boost) | 24 | 0.417 | 0.521 | 0.688 | 0.729 | 0.667 | 0.319 | 0.275 | 0.542 | 0.390 | 45.8 |
| 2. BM25 only (all doc chunks) | 24 | 0.521 | 0.750 | 0.792 | 0.917 | 0.750 | 0.444 | 0.400 | 0.683 | 0.584 | 53.2 |
| 3. Hybrid (no reranker) | 24 | 0.562 | 0.729 | 0.771 | 0.771 | 0.750 | 0.431 | 0.367 | 0.689 | 0.480 | 7.9 |
| 4. Hybrid + cross-encoder rerank (default) | 24 | 0.562 | 0.771 | 0.854 | 0.875* | 0.833 | 0.500 | 0.408 | 0.740 | 0.560 | 119.2 |

*`R@10*` for Config 4 (`hybrid_rerank`) is capped at 8 returned chunks (`RERANKER_TOP_N=8`).

## Overall (All 4 Documents)
*Corpus: 4 docs, 331 pages (323 non-empty), 3395 chunks | All 4 documents (48 answerable queries)*

| Config | N | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Semantic only (raw cosine, pre-boost) | 48 | 0.469 | 0.667 | 0.771 | 0.792 | 0.750 | 0.340 | 0.262 | 0.602 | 0.503 | 39.2 |
| 2. BM25 only (all doc chunks) | 48 | 0.531 | 0.740 | 0.844 | 0.906 | 0.812 | 0.410 | 0.354 | 0.697 | 0.647 | 26.8 |
| 3. Hybrid (no reranker) | 48 | 0.490 | 0.740 | 0.802 | 0.802 | 0.792 | 0.403 | 0.321 | 0.642 | 0.543 | 7.0 |
| 4. Hybrid + cross-encoder rerank (default) | 48 | 0.521 | 0.771 | 0.854 | 0.865* | 0.833 | 0.437 | 0.346 | 0.688 | 0.603 | 134.1 |

*`R@10*` for Config 4 (`hybrid_rerank`) is capped at 8 returned chunks (`RERANKER_TOP_N=8`).

## Per-Document Breakdown (Other 3 Small Documents)
*Corpus: 4 docs, 331 pages (323 non-empty), 3395 chunks*

## Document: `batch28_curriculum`
*Corpus: 4 docs, 331 pages (323 non-empty), 3395 chunks | 1 pages, 30 chunks, 10 answerable queries (small-doc caveat applies)*

| Config | N | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Semantic only (raw cosine, pre-boost) | 10 | 0.800 | 1.000 | 1.000 | 1.000 | 1.000 | 0.467 | 0.340 | 0.883 | 0.723 | 38.6 |
| 2. BM25 only (all doc chunks) | 10 | 0.650 | 0.800 | 0.900 | 0.900 | 0.900 | 0.500 | 0.440 | 0.775 | 0.724 | 0.4 |
| 3. Hybrid (no reranker) | 10 | 0.600 | 1.000 | 1.000 | 1.000 | 1.000 | 0.567 | 0.420 | 0.783 | 0.718 | 6.0 |
| 4. Hybrid + cross-encoder rerank (default) | 10 | 0.600 | 1.000 | 1.000 | 1.000* | 1.000 | 0.533 | 0.420 | 0.767 | 0.744 | 118.5 |

*`R@10*` for Config 4 (`hybrid_rerank`) is capped at 8 returned chunks (`RERANKER_TOP_N=8`).

## Document: `orbitmind_proposal`
*Corpus: 4 docs, 331 pages (323 non-empty), 3395 chunks | 6 pages, 22 chunks, 8 answerable queries (small-doc caveat applies)*

| Config | N | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Semantic only (raw cosine, pre-boost) | 8 | 0.375 | 0.750 | 0.750 | 0.750 | 0.750 | 0.333 | 0.200 | 0.521 | 0.569 | 36.4 |
| 2. BM25 only (all doc chunks) | 8 | 0.625 | 0.750 | 1.000 | 1.000 | 1.000 | 0.333 | 0.250 | 0.750 | 0.812 | 0.4 |
| 3. Hybrid (no reranker) | 8 | 0.375 | 0.750 | 0.750 | 0.750 | 0.750 | 0.333 | 0.200 | 0.562 | 0.612 | 6.0 |
| 4. Hybrid + cross-encoder rerank (default) | 8 | 0.375 | 0.750 | 0.750 | 0.750* | 0.750 | 0.333 | 0.200 | 0.521 | 0.579 | 184.8 |

*`R@10*` for Config 4 (`hybrid_rerank`) is capped at 8 returned chunks (`RERANKER_TOP_N=8`).

## Document: `anomaly2_b`
*Corpus: 4 docs, 331 pages (323 non-empty), 3395 chunks | 6 pages, 24 chunks, 6 answerable queries (small-doc caveat applies)*

| Config | N | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Semantic only (raw cosine, pre-boost) | 6 | 0.250 | 0.583 | 0.750 | 0.750 | 0.667 | 0.222 | 0.167 | 0.478 | 0.500 | 17.8 |
| 2. BM25 only (all doc chunks) | 6 | 0.250 | 0.583 | 0.750 | 0.750 | 0.667 | 0.222 | 0.167 | 0.552 | 0.551 | 0.2 |
| 3. Hybrid (no reranker) | 6 | 0.167 | 0.333 | 0.667 | 0.667 | 0.667 | 0.111 | 0.133 | 0.325 | 0.408 | 6.0 |
| 4. Hybrid + cross-encoder rerank (default) | 6 | 0.417 | 0.417 | 0.750 | 0.750* | 0.667 | 0.167 | 0.167 | 0.575 | 0.572 | 152.2 |

*`R@10*` for Config 4 (`hybrid_rerank`) is capped at 8 returned chunks (`RERANKER_TOP_N=8`).

## By Query Type (Overall, N=48)
*Corpus: 4 docs, 331 pages (323 non-empty), 3395 chunks*

### Query Type: `direct_lookup` (N=12)

| Config | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Semantic only (raw cosine, pre-boost) | 0.250 | 0.417 | 0.667 | 0.667 | 0.667 | 0.167 | 0.167 | 0.381 | 0.349 | 43.9 |
| 2. BM25 only (all doc chunks) | 0.500 | 0.833 | 1.000 | 1.000 | 1.000 | 0.417 | 0.367 | 0.708 | 0.722 | 31.3 |
| 3. Hybrid (no reranker) | 0.333 | 0.667 | 0.667 | 0.667 | 0.667 | 0.306 | 0.250 | 0.500 | 0.426 | 8.5 |
| 4. Hybrid + cross-encoder rerank (default) | 0.500 | 0.667 | 0.750 | 0.750* | 0.750 | 0.306 | 0.250 | 0.590 | 0.506 | 169.2 |

### Query Type: `paraphrased` (N=12)

| Config | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Semantic only (raw cosine, pre-boost) | 0.250 | 0.583 | 0.708 | 0.792 | 0.667 | 0.278 | 0.217 | 0.415 | 0.424 | 43.4 |
| 2. BM25 only (all doc chunks) | 0.417 | 0.500 | 0.583 | 0.750 | 0.583 | 0.250 | 0.200 | 0.509 | 0.482 | 25.3 |
| 3. Hybrid (no reranker) | 0.292 | 0.708 | 0.875 | 0.875 | 0.833 | 0.333 | 0.283 | 0.561 | 0.496 | 6.5 |
| 4. Hybrid + cross-encoder rerank (default) | 0.333 | 0.875 | 0.958 | 1.000* | 0.917 | 0.417 | 0.333 | 0.614 | 0.596 | 110.1 |

### Query Type: `multi_part` (N=12)

| Config | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Semantic only (raw cosine, pre-boost) | 0.708 | 0.833 | 0.875 | 0.875 | 0.833 | 0.500 | 0.367 | 0.861 | 0.617 | 34.4 |
| 2. BM25 only (all doc chunks) | 0.417 | 0.708 | 0.875 | 0.958 | 0.750 | 0.417 | 0.417 | 0.694 | 0.624 | 25.5 |
| 3. Hybrid (no reranker) | 0.583 | 0.750 | 0.833 | 0.833 | 0.833 | 0.444 | 0.383 | 0.715 | 0.543 | 6.5 |
| 4. Hybrid + cross-encoder rerank (default) | 0.583 | 0.708 | 0.875 | 0.875* | 0.833 | 0.528 | 0.450 | 0.812 | 0.642 | 148.7 |

### Query Type: `numeric_exact` (N=12)

| Config | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Semantic only (raw cosine, pre-boost) | 0.667 | 0.833 | 0.833 | 0.833 | 0.833 | 0.417 | 0.300 | 0.750 | 0.621 | 35.1 |
| 2. BM25 only (all doc chunks) | 0.792 | 0.917 | 0.917 | 0.917 | 0.917 | 0.556 | 0.433 | 0.875 | 0.760 | 25.0 |
| 3. Hybrid (no reranker) | 0.750 | 0.833 | 0.833 | 0.833 | 0.833 | 0.528 | 0.367 | 0.792 | 0.707 | 6.3 |
| 4. Hybrid + cross-encoder rerank (default) | 0.667 | 0.833 | 0.833 | 0.833* | 0.833 | 0.500 | 0.350 | 0.736 | 0.668 | 108.5 |

## Bootstrap 95% Confidence Intervals (10,000 resamples, seed=42)
*Corpus: 4 docs, 331 pages (323 non-empty), 3395 chunks*

### RBI Annual Report (N=24, headline)

| Config | Recall@5 [95% CI] | MRR [95% CI] |
|---|---|---|
| 1. Semantic only (raw cosine, pre-boost) | 0.688 [0.500, 0.854] | 0.542 [0.364, 0.716] |
| 2. BM25 only (all doc chunks) | 0.792 [0.625, 0.938] | 0.683 [0.527, 0.826] |
| 3. Hybrid (no reranker) | 0.771 [0.604, 0.917] | 0.689 [0.514, 0.850] |
| 4. Hybrid + cross-encoder rerank (default) | 0.854 [0.708, 0.979] | 0.740 [0.594, 0.875] |

### Overall (N=48)

| Config | Recall@5 [95% CI] | MRR [95% CI] |
|---|---|---|
| 1. Semantic only (raw cosine, pre-boost) | 0.771 [0.646, 0.875] | 0.602 [0.484, 0.717] |
| 2. BM25 only (all doc chunks) | 0.844 [0.740, 0.938] | 0.697 [0.592, 0.796] |
| 3. Hybrid (no reranker) | 0.802 [0.688, 0.906] | 0.642 [0.527, 0.754] |
| 4. Hybrid + cross-encoder rerank (default) | 0.854 [0.750, 0.938] | 0.688 [0.579, 0.792] |

## Paired Bootstrap: Hybrid (No Rerank) vs. Hybrid + Rerank
Difference defined as `hybrid_rerank - hybrid_no_rerank` (positive favors reranker).

### RBI Annual Report (N=24, headline)

| Metric | Mean Diff | 95% CI | Two-sided p | Significant (α=0.05)? |
|---|---:|---|---:|---|
| `recall@1` | +0.000 | [-0.229, +0.250] | 1.0000 | **No (not significant)** |
| `recall@5` | +0.083 | [+0.000, +0.208] | 0.2548 | **No (not significant)** |
| `precision@5` | +0.042 | [-0.025, +0.117] | 0.2884 | **No (not significant)** |
| `mrr` | +0.051 | [-0.118, +0.229] | 0.5906 | **No (not significant)** |
| `ndcg@10` | +0.080 | [-0.009, +0.182] | 0.0806 | **No (not significant)** |

### Overall (N=48)

| Metric | Mean Diff | 95% CI | Two-sided p | Significant (α=0.05)? |
|---|---:|---|---:|---|
| `recall@1` | +0.031 | [-0.115, +0.188] | 0.7400 | **No (not significant)** |
| `recall@5` | +0.052 | [+0.000, +0.115] | 0.0870 | **No (not significant)** |
| `precision@5` | +0.025 | [-0.013, +0.062] | 0.2094 | **No (not significant)** |
| `mrr` | +0.046 | [-0.060, +0.158] | 0.4146 | **No (not significant)** |
| `ndcg@10` | +0.060 | [+0.001, +0.123] | 0.0454 | Yes |

## Unanswerable Queries & Offline Refusal Gates
Evaluated using DocuMind's exact **offline** refusal gates from `app/services/agent_service.py`: Gate #1 (empty chunks), Gate #2 (`best_score < 0.25`), and Gate #2.5 (`_has_topical_match`, bypass disabled at `1.5`).

> **VERIFY:** LLM-dependent refusal gates — Gate #3 (`_is_hedging` / `has_answer=False`) and Gate #4 (`_grounding_gate`: who-evasion + qualifier-distance date check) — plus LangGraph router behavior cannot run without `GROQ_API_KEY`. Full end-to-end `/api/ask` refusal rates are therefore **VERIFY**.

| Config | Unans Set | Refused / Total | Refusal Rate (Recall) | Precision | False Refusal Rate (Answerable) | Gate Breakdown (Unans) |
|---|---|---:|---:|---:|---:|---|
| `hybrid_no_rerank` | All (N=16) | 10/16 | 0.625 | 0.385 | 0.333 (16/48) | gate_2_5_topical_match:7, gate_2_confidence_floor:3, passed_offline_gates:6 |
| `hybrid_no_rerank` | Original (N=10) | 8/10 | 0.800 | 0.333 | 0.333 (16/48) | gate_2_5_topical_match:5, gate_2_confidence_floor:3, passed_offline_gates:2 |
| `hybrid_no_rerank` | Near-miss (N=6) | 2/6 | 0.333 | 0.111 | 0.333 (16/48) | gate_2_5_topical_match:2, passed_offline_gates:4 |
| `hybrid_rerank` | All (N=16) | 11/16 | 0.688 | 0.393 | 0.354 (17/48) | gate_2_5_topical_match:7, gate_2_confidence_floor:4, passed_offline_gates:5 |
| `hybrid_rerank` | Original (N=10) | 9/10 | 0.900 | 0.346 | 0.354 (17/48) | gate_2_5_topical_match:5, gate_2_confidence_floor:4, passed_offline_gates:1 |
| `hybrid_rerank` | Near-miss (N=6) | 2/6 | 0.333 | 0.105 | 0.354 (17/48) | gate_2_5_topical_match:2, passed_offline_gates:4 |
