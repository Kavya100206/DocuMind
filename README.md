# DocuMind — PDF-Constrained Conversational Agent

A grounded question-answering agent for PDF document repositories. DocuMind
combines a hybrid retrieval pipeline (FAISS + BM25 + cross-encoder reranking)
with a LangGraph agentic loop and a hard refusal contract that enforces that
the system answers only from the user's selected PDF or refuses. Multilingual
(English + Hindi), Drive-integrated, and instrumented end-to-end with an
observability panel and a retrieval trace mode. See
[Retrieval Evaluation](#retrieval-evaluation) for offline benchmark results.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agent_Loop-1c3d5a?style=flat)](https://github.com/langchain-ai/langgraph)
[![Groq](https://img.shields.io/badge/Groq-Llama_3.3_70B-f55036?style=flat)](https://groq.com/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-1abc9c?style=flat)](https://github.com/facebookresearch/faiss)
[![Multilingual](https://img.shields.io/badge/Multilingual-EN_%2B_HI-purple?style=flat)](https://pypi.org/project/langdetect/)
[![Google Drive](https://img.shields.io/badge/Google_Drive-Integrated-4285F4?style=flat&logo=googledrive)](https://developers.google.com/drive)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## The Problem

Standard RAG applications fail in production. Naive setups hallucinate when
context is missing, rely on chunking strategies that destroy document
structure, and use vector-only similarity that misses exact keyword matches
("DSA I" vs "DSA II"). Worse, most basic implementations have **no hard
contract** preventing the LLM from drawing on its own training data when the
chunks don't contain the answer — which means a "grounded" RAG can still
fabricate a confident answer that has no source in the user's PDF.

## The Solution

DocuMind enforces a **PDF-constrained contract**: every response is either
strictly grounded in the user-selected document or is a refusal. The system
combines a 6-stage hybrid retrieval pipeline, a LangGraph agentic loop that
chooses retrieval tools and validates results, and a layered refusal gate
(topical relevance → hedging detection → qualifier-distance grounding) that
catches subtle hallucination traps where chunk vocabulary overlaps with the
question but the specific fact is not present.

---

## Features

### Refusal & Safety (the differentiator)
- **Hard Refusal Contract** — when grounding fails, the API returns `has_answer=false`, `confidence=0.0`, `citations=[]` with a localized refusal message. No soft fallbacks, no hedged guesses.
- **Qualifier-Distance Grounding Gate** — catches the realistic hallucination trap where chunk vocabulary matches the question but the specific fact doesn't (e.g. doc mentions e₹-Retail and rural India separately, but no rural-rollout date exists).
- **Strict PDF Isolation** — `/api/ask` rejects missing/empty `document_id` with 400 before any retrieval runs.
- **Topical relevance gate + hedging detection** — additional layered checks that convert weak responses into structured refusals.

### Retrieval & Reasoning
- **Hybrid Retrieval** — FAISS (65% semantic) + BM25 (35% lexical), reranked by a cross-encoder on the top 10. Candidates come from a FAISS pool of `FAISS_CANDIDATE_K` (default `200`) before the `document_id` filter is applied. Lexical boosting for exact tokens, roman numerals, and section headers.
- **Section-Aware Chunking** — preserves document structure (section headers, semantic blocks) instead of splitting on character count.
- **LangGraph Agent Loop** — stateful directed graph; an LLM picks the retrieval tool (`vector_search` / `keyword_search` / `summarize_document`) and a downstream evaluator decides whether to answer, retry, or refuse.
- **Conversational Memory + Query Rewriting** — session history feeds query rewriting to resolve pronouns and implicit references before retrieval.

### Multilingual & Integrations
- **English + Hindi** — language detection via `langdetect`; the test suite asserts Devanagari-script responses to catch silent English fallbacks.
- **Google Drive Ingestion** — OAuth2 sync; Drive uploads share the same chunking/embedding pipeline as manual uploads. Webhook push notifications supported.

### UI & Observability
- **Refusal UI + Confidence Bar + Citation Accordions** — distinct visual treatment for refusals so a refusal can never be confused with a grounded answer.
- **Retrieval Trace Mode** — toggle that reveals retrieved chunks with full FAISS/BM25/hybrid/reranker score breakdown.
- **Observability Panel** — live view of agent tool selection, refusal-gate decisions, and confidence-score components.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Vanilla JavaScript, HTML, CSS |
| Backend | FastAPI (Python 3.11), SQLAlchemy |
| Database | PostgreSQL (NeonDB) |
| Agent Framework | LangGraph |
| AI / LLM | Groq API (LLaMA 3.3 70B Versatile) |
| Vector Store | FAISS (Facebook AI Similarity Search) |
| Lexical Search | rank_bm25 (BM25Okapi) |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Reranker | cross-encoder/ms-marco-MiniLM-L-2-v2 |
| Language Detection | langdetect |
| External Storage | Google Drive API (google-api-python-client + google-auth-oauthlib) |

---

## Architecture

```
User Query
    │
    ▼
[ Language Detect ] ── EN / HI
    │
    ▼
[ Query Rewriter ] ── pronoun / context resolution from session memory
    │
    ▼
[ LangGraph Agent Loop ]
    │
    ├─▶ router_node ── LLM picks a tool (semantic / lexical / summarize)
    │
    ├─▶ tool_node ── runs hybrid retrieval + cross-encoder rerank
    │
    └─▶ evaluate_node ── confidence + grounding gates
            │
            ├── pass → generate answer + citations
            │
            └── fail → strict refusal (localized)

Hybrid Retrieval = FAISS (65%) ⊕ BM25 (35%)  →  Cross-Encoder Top-K
Refusal Gate     = Topical Relevance → Hedging Detection → Qualifier-Distance
```

### Key Architectural Decisions

- **LangGraph Agentic Loop** — Instead of a fixed pipeline, an LLM router picks the retrieval tool per query and a downstream evaluation node decides whether the chunks are good enough to answer or whether to retry / refuse. This keeps query-shape dependent logic (summary vs. factual vs. follow-up) out of hardcoded heuristics.
- **Hard Refusal Contract** — When any grounding gate trips, the response is structurally a refusal: `has_answer=false`, `confidence=0.0`, `citations=[]`, refusal message localized to the user's language. This is what prevents the system from fabricating answers when chunks are weak. See [docs/TECHNICAL.md §2.A](docs/TECHNICAL.md#a-hard-refusal-contract--the-load-bearing-decision) for the full rationale.
- **Qualifier-Distance Grounding** — The most realistic hallucination failure isn't off-topic queries; it's queries whose vocabulary appears in the chunks but whose specific fact does not (the I3 "rural rollout date" trap). A heuristic check fires when the answer asserts strong grounding ("explicitly stated", "according to the report") and verifies that ≥66% of question qualifiers cluster within ~100 chars of the cited date in the actual chunks. Failure → hard refusal.
- **Dual Retrieval Execution** — Searches run against both the user's raw query and the rewritten standalone query; results are merged for maximum coverage.
- **Weighted Hybridization** — Vector and lexical scores are normalized to a consistent scale and merged 65% semantic / 35% lexical.
- **Lazy-Loaded Cross-Encoders** — Cross-encoder models are loaded on demand and applied only to the top 10 merged candidates, keeping retrieval latency ~120ms.
- **Ephemeral FAISS Strategy** — The FAISS index is rebuilt from the persistent PostgreSQL chunk store on startup if missing, so vector state is always deterministically synchronized with relational metadata.

---

## API Endpoints

### Documents
| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/documents/` | List all synced documents and status |
| POST | `/api/documents/upload` | Ingest and process a new PDF |
| GET | `/api/documents/:id` | Check processing status of a specific document |
| DELETE | `/api/documents/:id` | Delete document and cascade remove chunks |

### Question Answering
| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/ask` | Submit a natural-language question (English or Hindi) and receive a grounded answer or a structured refusal |
| DELETE | `/api/session/:id` | Clear conversation memory for a session |

### Google Drive
| Method | Endpoint | Description |
|---|---|---|
| GET | `/auth/google` | Start the Google OAuth2 consent flow |
| GET | `/auth/google/callback` | OAuth2 callback — exchanges the code for tokens |
| GET | `/api/drive/files` | List the authenticated user's Drive files (PDFs + Docs) |
| POST | `/api/drive/ingest` | Ingest a Drive file through the standard pipeline |
| POST | `/api/drive/webhook` | Receive Drive change push notifications |

### System
| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/system/stats` | Global statistics (documents, chunks, pages) |

---

## Retrieval Evaluation

A frozen 64-query gold set (48 answerable, 16 unanswerable) built from the source PDFs, with spans written from the extracted text and never from retrieval output. Corpus: 4 documents, 331 pages (323 non-empty), 3,395 chunks. The RBI Annual Report (3,319 chunks, 24 answerable queries) is the headline benchmark; the three other documents have 22 to 30 chunks each, so recall there is easy by construction.

Metrics: recall@k (fractional and strict for multi-part queries), precision@k, MRR, nDCG@10, bootstrap 95% confidence intervals, and paired bootstrap for comparisons. Reproduce with the commands in [`eval/README.md`](eval/README.md).

What it found:
- The apparent reranker gain over hybrid without rerank (recall@5 `0.771` to `0.854` on the RBI report) was an artifact: the non-reranked path fetched 20 candidates instead of 40 because of a bug in `search_chunks_fast`. At matched `k=40` on the RBI report, recall@5 is identical (`0.854` vs `0.854`), with `MRR` `0.764` vs `0.740` and `nDCG@10` `0.587` vs `0.560` (non-reranked vs reranked).
- `search_chunks` took a global top-40 from FAISS and filtered to one document afterwards, starving small documents. The pool is now `FAISS_CANDIDATE_K` (default `200`).

Result of the fix (`hybrid_rerank`, `k=40` to `k=200`, N=24 per subset):
- RBI report nDCG@10: `0.560` to `0.611` (`+0.050`, paired bootstrap `p=0.013`)
- Small documents recall@5: `0.854` to `0.979` (not significant, `p=0.076`)
- Latency: about `+3 ms` per query overall on the non-reranked path (`6.6` to `9.6 ms`; `+4.9 ms` on RBI alone), measured after warmup
- `search_chunks_fast` now returns at most `k` results (a regression test caught it returning 200)

Limitations:
- N=24 per subset, so most recall@5 and MRR differences are not statistically significant.
- Refusal gates were measured offline only (confidence floor and topical gates). The live LLM gates and `/api/ask` end to end were not evaluated.
- The eval calls the retrieval functions directly, not the LangGraph agent.
- No Hindi document in the eval corpus.

---

## Getting Started

### Prerequisites

- Python 3.11 or higher
- PostgreSQL database
- Groq API Key

### Installation

1. Clone the repository and navigate to the project directory.
2. Create and activate a Python virtual environment.
3. Install dependencies: `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and configure your database and API keys.

### Running the Server

Start the application using Uvicorn:
`uvicorn app.main:app --reload --port 8000`

The REST API and frontend UI are available at `http://localhost:8000`.

### MCP Integration

The Model Context Protocol (MCP) server is exposed via SSE at `http://localhost:8000/mcp/sse`. To connect an MCP client (such as Claude Desktop or the MCP Inspector), configure the client to use the SSE transport and provide the Bearer token specified by your `MCP_TOKEN` environment variable.
