# Failure Analysis (`hybrid_rerank`, Default Config)

*Corpus: 4 docs, 331 pages (323 non-empty), 3,395 chunks | Frozen gold set: 48 answerable queries | Config: `4. Hybrid + cross-encoder rerank (default)` (`eval/results.json`). No tuning was performed.*

---

## Headline: RBI Annual Report Top-5 Failures (`recall_strict@5 < 1.0`, 4 / 24 queries)

On the headline `rbi_annual_report` (3,319 chunks, N=24), `hybrid_rerank` achieved `R@5 = 0.854` (`R_strict@5 = 0.833`), missing 4 queries in the top 5 (3 complete misses + 1 partial multi-part/false-match miss).

### 1. `rbi-dir-01` (`direct_lookup`) — `R@5 = 0.00`, `R@10 = 0.00`, `MRR = 0.00`
- **Query:** *Who is the Chief Financial Officer of the Reserve Bank of India as on May 26, 2025?*
- **Expected span (p.8):** `Sudha Balakrishnan (Chief Financial Officer)`
- **Retrieved top 5:**
  1. p.228 (`rerank=0.9916`, `hyb=0.8299`): `[ANNUAL REPORT 2024-25] Shri Sanjay Malhotra, Secretary, Department of Executive Directors...`
  2. p.228 (`rerank=0.9283`, `hyb=0.8431`): `[ANNUAL REPORT 2024-25] XI.14 The Central Government re-appointed on February 28, 2025...`
  3. p.209 (`rerank=0.8877`, `hyb=0.9604`): `[Podcasts] Agenda for 2025-26 India’s perspectives were articulated...`
  4. p.294 (`rerank=0.8762`, `hyb=0.8578`): `[Year Date Topic] Reserve Bank of India (Financial Services provided by Banks)...`
  5. p.252 (`rerank=0.8669`, `hyb=0.8256`): `[ANNUAL REPORT 2024-25 RESERVE BANK OF INDIA] BALANCE SHEET AS O...`
- **Should have been:** `meta[21]` (p.8, `sec='PRINCIPAL OFFICERS'`, containing `...... Sudha Balakrishnan (Chief Financial Officer)`).
- **Other configs:** `semantic=0.00`, `bm25=1.00`, `hybrid_no_rerank=0.00`.
- **One-line guess why:** Heavy dot-leader formatting (`..........`) in the Principal Officers directory dilutes the dense embedding, so the chunk missed FAISS's top-40 candidate pool before BM25 ever ran.

### 2. `rbi-num-04` (`numeric_exact`) — `R@5 = 0.00`, `R@10 = 0.00`, `MRR = 0.00`
- **Query:** *What was the combined gross market borrowing of central and state governments completed in 2024-25?*
- **Expected span (p.175):** `₹24.7 lakh crore, which was 3.0 per cent lower`
- **Retrieved top 5:**
  1. p.178 (`rerank=0.9987`, `hyb=0.9052`): `[ANNUAL REPORT 2024-25] The share of market borrowings in financing the lakh crore...`
  2. p.176 (`rerank=0.9974`, `hyb=0.8234`): `Table VII.1: Market Borrowings of the Central Government (₹ crore)...`
  3. p.181 (`rerank=0.9953`, `hyb=0.9663`): `[PUBLIC DEBT MANAGEMENT] 4. Conclusion as against ₹2,06,441 crore...`
  4. p.174 (`rerank=0.9932`, `hyb=0.8811`): `[goals for 2024-25] VII.2 Market borrowings by the central...`
  5. p.174 (`rerank=0.9721`, `hyb=0.9329`): `[goals for 2024-25] Bank ensured the completion of the market...`
- **Should have been:** `meta[1564]` (p.175, `sec='Implementation Status'`, containing `VII.5 The Reserve Bank successfully completed ... ₹24.7 lakh crore`).
- **Other configs:** `semantic=0.00`, `bm25=1.00`, `hybrid_no_rerank=0.00`.
- **One-line guess why:** Two-column PDF interleaving scrambled paragraph VII.5 with an adjacent column, so semantically cleaner Chapter VII pages crowded it out of FAISS top-40 (while exact-keyword BM25 found it in top 5).

### 3. `rbi-num-02` (`numeric_exact`) — `R@5 = 0.00`, `R@10 = 0.00`, `MRR = 0.00`
- **Query:** *In Table III.6, what was the March 2025 WALR for fresh rupee credit card loans?*
- **Expected span (p.125):** `Mar-25 10.02 8.33 9.69 8.56 8.45 9.18 8.55 10.37 10.47 37.72 8.07`
- **Retrieved top 5:**
  1. p.123 (`rerank=0.9978`, `hyb=0.9540`): `[MONETARY POLICY OPERATIONS] Consequently, the WALR on outstanding rupee...`
  2. p.124 (`rerank=0.9961`, `hyb=1.0485`): `[ANNUAL REPORT 2024-25] WALR on outstanding rupee loans of PSBs...`
  3. p.125 (`rerank=0.8604`, `hyb=0.9148`): `MONETARY POLICY OPERATIONS Table III.6: Sector-wise WALR of SCBs (Excluding RRBs) - Fresh Rupee Loans...`
  4. p.122 (`rerank=0.7792`, `hyb=0.7617`): `[Outstanding Rupee Loans] February 2019 to March 2022 (Easing Cycle) | -250...`
  5. p.122 (`rerank=0.7125`, `hyb=0.9396`): `Fresh Rupee Loans | WALR`
- **Should have been:** `meta[1133]` (or `[TABLE]` chunk `meta[1142]`) on p.125 containing the `Mar-25` numeric row (`37.72`).
- **Other configs:** `semantic=0.00`, `bm25=0.00`, `hybrid_no_rerank=0.00`.
- **One-line guess why:** Table-extraction and chunk-splitting severed Table III.6's header (`meta[1131]`, retrieved at #3!) from its `Mar-25` data row (`meta[1133]`/`meta[1142]`, tagged under spurious header `Export\nCredit`), leaving no lexical or semantic link from the row to "Table III.6", "WALR", or "Credit Card".

### 4. `rbi-par-05` (`paraphrased`) — `R@5 = 0.50`, `R_strict@5 = 0.00`, `R@10 = 1.00`, `MRR = 0.50`
- **Query:** *How sharply did India's digital rupee stock expand over the fiscal year?*
- **Expected spans (p.185):**
  - span 0: `The value of e₹ in circulation increased`
  - span 1: `by 334 per cent during 2024-25 (Table VIII.3).`
- **Retrieved top 5:**
  1. p.80 (`rerank=0.0545`, `hyb=0.9101`): `[ANNUAL REPORT 2024-25] During 2024-25, the Indian Rupee (INR) exhibited...`
  2. p.72 (`rerank=0.0080`, `hyb=0.8636`, `hits=[1]`): `Euro Area India 2019 ... c. Retail Digital Payments - India d. CB...` *(false overlap match on generic words!)*
  3. p.175 (`rerank=0.0016`, `hyb=0.8368`, `hits=[1]`): `Major Developments crore in the 30-year tenor...` *(false overlap match on generic words!)*
  4. p.268 (`rerank=0.0005`, `hyb=0.6015`): `Investments comprise dated Government...`
  5. p.32 (`rerank=0.0004`, `hyb=0.7544`, `hits=[1]`): `2024-25 [revised estimates (RE)] from 5.5 per cent of GDP...` *(false overlap match!)*
  *(Rank #7 was p.34 with `hits=[0]`, also NOT p.185!)*
- **Should have been:** The p.185 chunk containing `e₹ in circulation increased ... by 334 per cent during 2024-25 (Table VIII.3).`
- **Other configs:** `semantic=0.50`, `bm25=0.00`, `hybrid_no_rerank=0.50`.
- **One-line guess why:** Low lexical overlap paraphrase (`digital rupee stock expand` vs `e₹ in circulation increased`) missed p.185 completely; additionally, the 0.70 token-overlap rule falsely credited generic chunks (`p.72`, `p.175`, `p.32`, `p.34`) that lack `334` (a metric artifact documented in `NOTES.md`, without editing frozen `gold.jsonl`).

---

## Explicit Table-Extraction & OCR Check (`ano-num-01` and others)

- **`ano-num-01` (`5 outliers / 10`, p.3) was NOT a miss:** `hybrid_rerank` retrieved the exact chunk at **rank #1** (`R@1 = 1.00`, `R@5 = 1.00`, `MRR = 1.00`). However, `chunk_by_sections()` assigned `page_number=2` (inherited from `sec='EE'` starting on p.2) to the chunk holding p.3's contamination block — a minor citation-page shift even when content retrieval succeeded.
- **`rbi-num-02` (`Table III.6`, p.125) IS a confirmed table-extraction/chunk-splitting miss** across all 4 configs (see #3 above).
- **Non-RBI small-document misses (for completeness — NOT table extraction):**
  - `orb-dir-02` (`R@5 = 0.00`, `num_ret = 3`; `bm25 = 1.00`): Query *"What is the mandatory primary Advanced ML technique chosen in the proposal?"* — starved by global FAISS `k=40` post-filtering.
  - `orb-mul-02` (`R@5 = 0.00`, `num_ret = 1`; `bm25 = 1.00`): Query *"List all three limitations mentioned in Section 7 of the proposal."* — 39/40 global FAISS hits were RBI chunks, leaving only 1 OrbitMind chunk!
  - `ano-dir-02` (`R@5 = 0.00`, `num_ret = 2`; `bm25 = 1.00`): Query *"What does LOF stand for and what method is it based on?"* — starved to 2 chunks by global FAISS `k=40` post-filtering.
  - `ano-mul-01` (`R@5 = 0.50`, `R_strict@5 = 0.00`, `num_ret = 1`): Query *"Which two hyperparameters are listed on the final slide and what topics are announced for the next 2 classes?"* — starved to 1 chunk by global FAISS `k=40` post-filtering.

---

## Failure Clusters

| Cluster | Count | Queries | Shared Root Cause |
|---|---:|---|---|
| **A. Global FAISS top-40 candidate bottleneck (pre-filter starvation & missing BM25 recall)** | 6 (2 RBI + 4 small-doc) | `rbi-dir-01`, `rbi-num-04`, `orb-dir-02`, `orb-mul-02`, `ano-dir-02`, `ano-mul-01` | `search_chunks()` fetches global `k=40` across all 3,395 chunks *before* filtering to `document_id` and *before* running BM25. **5 of these 6 hit `R@5 = 1.00` under whole-doc `bm25_only`!** |
| **B. Table-extraction / chunk-split separation** | 1 (RBI) | `rbi-num-02` | Table III.6's header chunk was retrieved at #3, while its `Mar-25` data row was split into a separate chunk without header context. |
| **C. Low-overlap paraphrase + Unicode symbol (`e₹`) + overlap metric artifact** | 1 (RBI) | `rbi-par-05` | Query had near-zero lexical overlap with `e₹ in circulation`; `0.70` token-overlap rule also falsely matched generic chunks missing `334`. |

*(Bonus observation from offline refusal gates — not a top-5 retrieval failure: 17/48 answerable queries were falsely refused offline; 12 by `gate_2_5_topical_match` including 9/9 paraphrased queries that had `R@5 = 1.00`, and 5 by `gate_2_confidence_floor` (`< 0.25`) because sigmoid `reranker_score` can be `< 0.01` even on correct matches.)*
