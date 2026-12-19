# Stage 6 Proposal — Single Low-Risk Change (NOT Implemented)

> **Status:** Proposal only. No project code or default setting was changed. Waiting for your decision.

## Problem Backed by Evaluation Data
Cluster A in [failures.md](failures.md) explains **6 of the 8 total top-5 misses** across the corpus (2/4 on the headline RBI report and **4/4** on the smaller documents):
- `rbi-dir-01` (p.8 CFO Sudha Balakrishnan): `hybrid_rerank R@5 = 0.00`, **`bm25_only R@5 = 1.00`**
- `rbi-num-04` (p.175 ₹24.7 lakh crore borrowing): `hybrid_rerank R@5 = 0.00`, **`bm25_only R@5 = 1.00`**
- `orb-dir-02`, `orb-mul-02` (`orbitmind_proposal`, 22 chunks): starved to **3** and **1** returned chunks (`bm25_only R@5 = 1.00` on both)
- `ano-dir-02`, `ano-mul-01` (`anomaly2_b`, 24 chunks): starved to **2** and **1** returned chunks (`bm25_only R@5 = 1.00` on `ano-dir-02`)

**Root cause:** Both `search_chunks()` and `search_chunks_fast()` call `faiss_service.search(query_text=query, k=40)` against the **global** index (3,395 chunks; 97.8% RBI) *before* filtering to `document_id` and *before* running BM25. Any relevant chunk outside the global top-40 is permanently discarded — starving small documents and cutting BM25 off from exact-match chunks in the RBI report (which is why `bm25_only` achieved `R@10 = 0.917` on RBI while `hybrid_no_rerank` plateaued at `R@10 = 0.771`).

## Proposed Single Low-Risk Change (Config Flag Only)
Add **one** integer setting in `app/config/settings.py` (default kept at `40` so behavior is unchanged unless opted in):

```python
FAISS_CANDIDATE_K: int = 40  # Candidate flag to test: 200 (or 500)
```

Use `settings.FAISS_CANDIDATE_K` in place of the hardcoded `k=40` in `retrieval_service.search_chunks()` and `retrieval_service.search_chunks_fast()` (leaving `RERANKER_MAX_CANDIDATES=10`, `RERANKER_TOP_N=8`, `SIMILARITY_THRESHOLD=0.05`, and fusion weights `0.65 / 0.35` completely untouched).

*(Note on why not `RERANKER_TOP_N` or `STRONG_TOPICAL_BYPASS` first: raising `RERANKER_TOP_N` cannot rescue chunks that never entered the FAISS top-40 pool; `STRONG_TOPICAL_BYPASS` affects refusal gates rather than retrieval ranking and previously let I3-style hallucination traps slip through, as noted in `agent_service.py`.)*

## Expected Effect
- **Higher candidate recall on small documents:** With `FAISS_CANDIDATE_K=200` (or `500`), far more of the 22–24 chunk docs survive global top-`k` filtering before BM25 and reranking run — directly targeting `orb-dir-02`, `orb-mul-02`, `ano-dir-02`, and `ano-mul-01`.
- **Higher BM25 recall on RBI:** Widening the pool from 40 → 200 lets BM25 rescore `rbi-dir-01` and `rbi-num-04` if they fall between global rank 41 and 200.
- **Minimal latency & risk:** `IndexFlatIP.search()` over 3,395 384-dim vectors takes ~1 ms regardless of `k=40` vs `k=200`, and the cross-encoder still evaluates **at most 10 pairs** (`MAX_CANDIDATES=10`), so reranker latency does not increase.
- **Known limitation (caveat):** When one giant document dominates the index (3,319 vs 22 chunks), even `k=200` can still miss chunks for small docs on generic queries. A slightly larger follow-up (separate from this single-flag change) would be per-document `document_id` pre-filtering in FAISS or taking the union of top-K BM25 across all chunks of `document_id` before reranking.

## How to Test It (Before Deciding on Default)
1. **Frozen gold set:** Re-run `eval/run_eval.py` comparing `FAISS_CANDIDATE_K=40` (baseline) vs `FAISS_CANDIDATE_K=200` (and optionally `500`) on the **exact same frozen `eval/gold.jsonl`** and `eval/index/` (zero edits to queries or spans).
2. **Primary checks (paired bootstrap, 10,000 resamples, α=0.05):**
   - Headline RBI `recall@5`, `recall@10*`, `MRR`, and `nDCG@10` — must improve or show no regression.
   - Small-doc `num_returned` and `recall@5` — confirm starvation disappears (mean returned chunks rises from 1–3 toward `RERANKER_TOP_N=8`).
   - Latency (`Avg ms`) — confirm change is within noise (< 10 ms delta).
   - Offline refusal false-refusal rate and near-miss refusal rate — verify widening the pool does not increase unanswerable pass-through.
3. **Decision rule:** Leave the default at `40` unless the improvement on `recall@5` or `nDCG@10` is clearly positive (and does not regress RBI `MRR` or refusal rates) on the full frozen gold set.
