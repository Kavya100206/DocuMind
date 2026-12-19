# DocuMind Retrieval Evaluation Harness

Reproducible, offline retrieval evaluation harness under `eval/` on branch `retrieval-eval`.
Never modifies `data/faiss_index.{index,meta}`, never connects to Postgres or Groq, and never reads/prints `.env` values.

## Files
- `build_eval_index.py` — Extracts text and chunks the 4 approved PDFs (`rbi_annual_report`, `batch28_curriculum`, `orbitmind_proposal`, `anomaly2_b`) using DocuMind's existing `pdf_service.py` and `chunking_service.py`, builds an isolated FAISS index inside `eval/index/`.
- `corpus_manifest.json` — Document IDs, SHA-256 hashes, page counts, languages, chunk counts, and `eval/index/` hashes.
- `corpus_pages.json` — Extracted page-by-page text used for gold-set authoring and verbatim-span tests.
- `gold.jsonl` — Frozen gold set (48 answerable + 16 unanswerable = 64 queries; no chunk IDs).
- `unanswerable_check.md` — Case-insensitive full-document absence verification for all 16 unanswerable queries.
- `test_gold.py` — Unit tests verifying gold-set schema, counts, balance, no chunk IDs, and verbatim span presence.
- `metrics.py` — Retrieval metrics (`recall@1/3/5/10` fractional & strict, `precision@3/5`, `MRR`, binary `nDCG@10`), bootstrap CIs, paired bootstrap, and refusal metrics.
- `test_metrics.py` — Hand-verified unit tests for `metrics.py`.
- `run_eval.py` — Runs the 4 retrieval configurations directly (no LangGraph agent, no query rewriting) and writes `results.md` and `results.json`.
- `results.md` / `results.json` — Full metrics tables, bootstrap CIs, paired bootstrap, offline refusal gate results, and per-query rankings.
- `failures.md` — Top-5 failure analysis and root-cause clusters for `hybrid_rerank`.
- `PROPOSAL.md` — Single low-risk config-flag fix proposal (not implemented).
- `baseline_tests.md` — Stage 1 baseline test check (`tests/` directory absent in checkout).
- `baseline_index_hashes.json` — SHA-256 hashes of `data/faiss_index.{index,meta}` recorded before any eval work.
- `NOTES.md` — Assumptions, deviations, caveats, and `VERIFY` items.

## Exact Commands to Reproduce (macOS arm64, zsh)

1. Create external Python 3.11 venv and install dependencies (skip if `~/venvs/documind-eval` already exists):
```zsh
/opt/homebrew/bin/python3.11 -m venv ~/venvs/documind-eval
~/venvs/documind-eval/bin/python -m pip install --upgrade pip
~/venvs/documind-eval/bin/python -m pip install numpy==1.26.3 torch==2.2.2 transformers==4.41.2 sentence-transformers==2.7.0
~/venvs/documind-eval/bin/python -m pip install faiss-cpu==1.7.4 rank-bm25==0.2.2 pdfplumber==0.10.3 PyPDF2==3.0.1 langdetect==1.0.9
~/venvs/documind-eval/bin/python -m pip install "pydantic>=2.8.0" "pydantic-settings>=2.1.0" "python-dotenv>=1.0.0" sqlalchemy==2.0.25 psycopg2-binary==2.9.9 groq langgraph==0.2.28 langchain-core==0.3.15 pytest
```

2. Build the isolated eval index inside `eval/index/` (writes nothing to `data/`):
```zsh
~/venvs/documind-eval/bin/python eval/build_eval_index.py
```

3. Run all eval unit tests (gold-set verbatim spans + hand-verified metrics):
```zsh
~/venvs/documind-eval/bin/python -m pytest -v eval/
```

4. Run the 4-configuration retrieval evaluation and regenerate `eval/results.md` + `eval/results.json`:
```zsh
~/venvs/documind-eval/bin/python eval/run_eval.py
```

5. Safety checks (existing `data/` index hashes unchanged, zero tracked edits outside `eval/`):
```zsh
shasum -a 256 data/faiss_index.index data/faiss_index.meta
git diff --ignore-cr-at-eol --stat main
```
