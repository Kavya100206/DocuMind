# DocuMind Retrieval Evaluation — Notes & Assumptions

## Environment & Package Deviations
- **External venv:** `/Users/kavya/venvs/documind-eval` (Python 3.11.16, macOS arm64). Repo `venv/` (Windows layout) was not touched and nothing was installed globally.
- **PyTorch wheel deviation:** `requirements.txt` specifies `torch==2.2.2+cpu` (Linux CPU index). On macOS arm64, installed `torch==2.2.2` instead.
- **Other pins:** All other requested versions installed cleanly without changes: `numpy==1.26.3`, `transformers==4.41.2`, `sentence-transformers==2.7.0`, `faiss-cpu==1.7.4`, `rank-bm25==0.2.2`, `pdfplumber==0.10.3`, `PyPDF2==3.0.1`, `langdetect==1.0.9`, `pydantic==2.14.4`, `pydantic-settings==2.16.4`, `python-dotenv==1.2.4`, `sqlalchemy==2.0.25`, `psycopg2-binary==2.9.9`, `groq==1.7.0`, `langgraph==0.2.28`, `langchain-core==0.3.15`, `pytest==9.2.0`.
- **OpenMP / SIGSEGV workaround:** The first combined import check (`faiss` + `sentence_transformers` + `CrossEncoder`) exited with code 139 during HuggingFace cache migration / default multi-threading. Importing `torch` first with `torch.set_num_threads(1)` and calling `faiss.omp_set_num_threads(1)` runs all three together cleanly.
- **Offline isolation:** Eval scripts set `DATABASE_URL=sqlite:///:memory:`, `GROQ_API_KEY=""`, and `DEBUG=False` in `os.environ` before importing `app.*`, and override `settings.VECTOR_STORE_PATH` to `eval/index/faiss_index`. No Postgres connection, no Groq API call, and no `.env` printing/reading occur.

## Corpus & Index Notes
- **Deployed index vs. eval index:** The existing `data/faiss_index.meta` (left completely untouched; SHA-256 baseline recorded in `eval/baseline_index_hashes.json`) holds 319 chunks across 2 documents: the RBI Annual Report 2024–25 stored as 310 page-level chunks (~3,515 chars/chunk, pages 3–316) and a resume with 9 chunks (UUID not matching any file in `uploads/`). The eval builds a **fresh isolated index** in `eval/index/` using the current `chunk_by_sections()` (`CHUNK_SIZE=600`, `CHUNK_OVERLAP=200`), producing 3,395 chunks across the 4 approved PDFs. Therefore, this evaluation measures the **current DocuMind retrieval pipeline**, not the deployed `data/` index.
- **Excluded documents:** Both resumes (`Kavya_Resume.pdf`, `suhaniResume.pdf`) were excluded (personal data / trivial queries).
- **Duplicate PDFs in `uploads/`:** SHA-256 deduplication found 13 files mapping to 6 unique PDFs (RBI ×2, Kavya Resume ×3, Batch'28 Curriculum ×4, OrbitMind Proposal ×2, Anomaly2_B ×1, suhaniResume ×1). `eval/build_eval_index.py` selects one canonical file per approved doc via Python `pathlib.Path.glob("*.pdf")` (never passing the apostrophe in the Batch'28 filename through a shell).
- **Hindi queries skipped:** `langdetect` and Devanagari character counts (`\u0900`–`\u097f`) confirmed `0` Devanagari characters across all 4 PDFs (all English). No Hindi document exists in the repo, so Hindi queries were skipped.
- **PDF extraction / chunking quirks observed:**
  - `rbi_annual_report`: 318 pages (8 blank/no-text pages: p.1, 2, 4, 5, 6, 26, plus 2 more). Two-column body pages interleave lines under `pdfplumber`, so gold spans on two-column pages use exact contiguous single-column substrings.
  - `batch28_curriculum`: 1 page with side-by-side tables; `pdfplumber` interleaves rows in plain text while `[TABLE]...[END TABLE]` preserves structured rows. `chunk_by_sections` detected 23 sections → 30 chunks (several headers are table fragments like `Title Credits`).
  - `orbitmind_proposal`: 6 pages, clean text, 17 sections → 22 chunks (minor URL artifact `ww+++++++++++++++w.eoportal.org` on p.3).
  - `anomaly2_b`: 6 pages, OCR slide deck with short noisy text (1,778 chars total, avg 73.2 chars/chunk, 24 chunks) and OCR header typos (`Ottrier`, `Intution`, `A\nLORI`).

## Repository Baseline Notes
- No `tests/` directory exists in this checkout despite references in `README.md` and `docs/TESTING.md`. `eval/baseline_tests.md` records `collected 0 items`. (Renamed from `.txt` because `.gitignore` ignores `*.txt`.)
- All 52 tracked files already show as `modified` in `git status` solely due to CRLF/LF line endings (`git diff --ignore-cr-at-eol --stat main` is empty). No existing tracked files were modified.

## Gold Set Construction & Freeze (`eval/gold.jsonl`)
- **Source provenance:** Every gold query and verbatim span was written exclusively from `eval/corpus_pages.json` (extracted PDF text). No web page and no web search were used anywhere during gold-set creation. (The two RBI URLs mentioned in Stage 1 docs were preexisting references in `README.md`/`docs/TESTING.md`, not used to build any query or span.)
- **Counts:** 64 total queries: **48 answerable** (12 `direct_lookup`, 12 `paraphrased`, 12 `multi_part`, 12 `numeric_exact`) + **16 `unanswerable`** (10 original + 6 `near_miss`: 3 RBI, 1 `batch28_curriculum`, 1 `orbitmind_proposal`, 1 `anomaly2_b`).
  - Note: Prompt said "6 near-miss unanswerable queries ... 3 from the RBI report, 1 each from two other docs" (which sums to 5). Adding 1 from each of the 3 non-RBI docs gives 3+1+1+1 = 6 cleanly.
- **Unanswerable absence proof:** `eval/unanswerable_check.md` runs case-insensitive full-document substring search for all 16 unanswerable queries. (Note: `modi` reports 33 substring hits inside words like `commodity`/`moderation`/`modification`, not Narendra Modi; `remuneration` refers to committee names like `Nomination and Remuneration Committee`.)
- **Document balance:** RBI Annual Report has 24/48 answerable (50.0%) and 31/64 total (48.4%).
- **Small-document caveat:** The three smaller documents have only 22–30 chunks (`batch28_curriculum`: 30, `orbitmind_proposal`: 22, `anomaly2_b`: 24), making `recall@5` easy by construction. Therefore, all results are reported **per document AND overall**, with **`rbi_annual_report` (3,319 chunks) as the headline benchmark**.
- **Span-to-chunk relevance rules (applied at eval time, no chunk IDs in gold set):**
  - Tokenizer: `re.findall(r"[a-zA-Z0-9\u20b9]+", text.lower())` (preserves numbers, Roman numerals, and `₹` currency symbol).
  - A chunk is relevant to a span iff `|tokens(span) ∩ tokens(chunk)| / |tokens(span)| >= 0.70`.
  - A chunk is relevant to a query (for binary relevance in `precision@k`, `MRR`, `nDCG@10`) iff it is relevant to **at least one** of that query's spans.
  - Across the 61 gold spans: **0 zero-match spans**, **avg 4.13 matching chunks/span**, **max 63**, **min 1**.
  - High-match caveat: `rbi-par-05` span 1 (`by 334 per cent during 2024-25 (Table VIII.3).`) matched 63 chunks because common words (`by`, `per`, `cent`, `during`, `2024`, `25`, `table`, `viii`, `3`) appear widely even without `334`. Reported unchanged per frozen rule.
- **Multi-part query scoring:** `recall@k` is reported in both modes:
  - *Fractional*: `(number of query spans covered by at least one relevant chunk in top k) / (total spans for query)`.
  - *Strict*: `1.0` iff ALL spans for the query are covered in top k, else `0.0`.
- **All 5 non-contiguous spans (how handled):**
  1. `b28-dir-02` span 0 (`ICP 4`, p.1) — table-pipe formatting splits `"ICP | 4"` in chunk text; token overlap `= 1.00`, matches cleanly.
  2. `b28-mul-01` span 0 (`Core Curriculum 130`, p.1) — table-pipe formatting (`"Core Curriculum | 130"`); token overlap `= 1.00`, matches cleanly.
  3. `b28-mul-01` span 1 (`Industry Immersion 12`, p.1) — table-pipe formatting (`"Industry Immersion | 12"`); token overlap `= 1.00`, matches cleanly.
  4. `b28-mul-01` span 2 (`Electives 20`, p.1) — table-pipe formatting (`"Electives | 20"`); token overlap `= 1.00`, matches cleanly.
  5. `ano-mul-01` span 1 (`Reduction\nDimensionality\nNext 2 classes\nClustering`, p.6) — split across two section-chunk headers (`Dimensionality` / `Clustering`); token overlap `= 0.83 >= 0.70`, matches cleanly.
- **FROZEN status:** `eval/gold.jsonl` is **frozen** after Part A (`eval/test_gold.py` passed 3/3; SHA-256: `ddcf5b1b9e175bb24837e2731ee0f027494ee3285dab27c4375b162e55edd167`). No queries or spans are edited after viewing retrieval results. Any labeling error discovered later is documented here and reported both with and without it.

## Stage 4 Heads-Up (Not Executed Yet)
- `semantic_only`: will call `faiss_service.search()` directly (or capture raw cosine scores before `_apply_lexical_boost`) so scores exclude the lexical boost.
- `bm25_only`: will propose running `bm25_service` over all chunks of the target `document_id` (matching `agent_tools.keyword_search`), so it reflects a genuine standalone BM25 baseline rather than BM25 over a FAISS-shortlisted pool — we will confirm and explain clearly in Stage 4.
- `hybrid_rerank`: `reranker_service.rerank()` takes `MAX_CANDIDATES=10` and returns `RERANKER_TOP_N=8`, so `recall@10` is capped at 8 results; this will be stated explicitly in `eval/results.md`.
- Direct retrieval calls: Stage 4 will call retrieval functions directly (not the LangGraph agent in `/api/ask`, which skips reranking on the `vector_search` branch) and state this explicitly.

## Stage 4 & 5 Observations (Post-Run, Gold Set Unchanged)
- **Latency measurement note:** `semantic_only` averaged 39.2 ms vs `hybrid_no_rerank` at 7.0 ms because `semantic_only` ran first on MPS (Apple Silicon GPU) before steady-state kernel warm-up. `bm25_only` averaged 53.2 ms on the 3,319-chunk RBI report (0.2–0.4 ms on the 22–30 chunk docs) because `rerank_with_bm25()` rebuilds `BM25Okapi` from scratch per query. `hybrid_rerank` averaged 119.2 ms on RBI and 134.1 ms overall.
- **Labeling / metric artifact observed after freeze (NOT edited in `gold.jsonl`):**
  - `rbi-par-05` span 1 (`by 334 per cent during 2024-25 (Table VIII.3).`) matched 63 chunks under the frozen `>= 0.70` token-overlap rule because common words (`by`, `per`, `cent`, `during`, `2024`, `25`, `table`, `viii`, `3`) appear widely without `334`. In `hybrid_rerank`, top-8 results did not actually contain page 185 even though `R@10` scored `1.00` via false matches on pages 32, 34, 72, and 175. Sensitivity note: excluding `rbi-par-05`, RBI `R@5` for `hybrid_rerank` would be 20/23 = `0.870` (instead of `0.854`), and `R@10*` would be 20/23 = `0.870` (instead of `0.875`).
  - `ano-num-01` (`5 outliers / 10`, p.3) was retrieved accurately at rank #1 (`R@1 = 1.00`), but `chunk_by_sections()` stamped `page_number=2` onto that chunk because the detected section header `EE` started on page 2.
- **Offline refusal-gate false positives:** On the 48 answerable queries, `hybrid_rerank` falsely refused 17 (35.4%):
  - 12 via `gate_2_5_topical_match` (`_has_topical_match`), including 9/9 paraphrased queries where retrieval **succeeded** at `R@5 = 1.00`!
  - 5 via `gate_2_confidence_floor` (`< 0.25`), including `rbi-par-01` (`R@5 = 1.00`, `reranker_score = 0.0067`) and `rbi-par-06` (`R@5 = 1.00`, `reranker_score = 0.0072`) because `agent_service._best_score()` compares sigmoid-normalized cross-encoder logits directly against `0.25`.
- **Small-doc starvation:** `orb-dir-02`, `orb-mul-02`, `ano-dir-02`, and `ano-mul-01` only received 1–3 chunks after `search_chunks()` filtered the global FAISS top-40 by `document_id`. Whole-doc `bm25_only` scored `R@5 = 1.00` on 3 of those 4.

## VERIFY Items
- **Gate #3 (`_is_hedging` / `has_answer=False`) & Gate #4 (`_grounding_gate`):** Require generated LLM answers via `GROQ_API_KEY`; cannot run offline. **VERIFY** end-to-end `/api/ask` refusal rate, refusal precision, and refusal recall with live Groq.
- **LangGraph router & query rewriting:** Not evaluated here because Stage 4 calls retrieval functions directly on raw queries without `GROQ_API_KEY`. **VERIFY** how often the router picks `vector_search` (which skips reranking via `search_chunks_fast`) vs `keyword_search` vs `fallback`.
- **Deployed `data/` index performance:** Eval ran on a fresh `chunk_by_sections()` index (3,395 chunks, 4 docs), NOT the deployed `data/` index (319 page-level chunks, 2 docs). **VERIFY** separately if numbers for the deployed page-chunked index are needed.
- **Hindi multilingual retrieval/refusal:** Skipped because no Hindi document exists in the repo (0 Devanagari chars across all 4 PDFs). **VERIFY** when a Hindi PDF is added.
- **Stage 6 proposal (`eval/PROPOSAL.md`):** `FAISS_CANDIDATE_K` flag is proposed only, not implemented or tested. **VERIFY** after approval.
