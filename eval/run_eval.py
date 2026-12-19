"""
Run DocuMind retrieval evaluation across 4 configurations on eval/gold.jsonl.

Safety & isolation:
- Uses eval/index/faiss_index.{index,meta} exclusively (never touches data/).
- Stubs Postgres session in-process and disables Groq/env keys before importing app.*.
- Never prints or logs API keys, env var values, or .env contents.
- Calls retrieval functions DIRECTLY (NOT the LangGraph agent in /api/ask).
- Raw query only (no LLM query rewriting).
"""

from __future__ import annotations

import collections
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List

# Force safe offline env overrides BEFORE importing any app.* module.
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["GROQ_API_KEY"] = ""
os.environ["DEBUG"] = "False"

import torch  # noqa: E402

torch.set_num_threads(1)

import faiss  # noqa: E402

faiss.omp_set_num_threads(1)

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from app.config.settings import settings  # noqa: E402

EVAL_VECTOR_STORE_PATH = EVAL_DIR / "index" / "faiss_index"
DATA_DIR = REPO_ROOT / "data"
assert EVAL_VECTOR_STORE_PATH.resolve().parent != DATA_DIR.resolve(), (
    "Refusing to read VECTOR_STORE_PATH from data/"
)
settings.VECTOR_STORE_PATH = str(EVAL_VECTOR_STORE_PATH)

from app.services import (  # noqa: E402
    agent_service,
    bm25_service,
    embedding_service,
    faiss_service,
    reranker_service,
    retrieval_service,
)
from eval import metrics  # noqa: E402

MANIFEST = json.loads((EVAL_DIR / "corpus_manifest.json").read_text(encoding="utf-8"))
DOC_FILENAMES = {d["doc_id"]: d["filename"] for d in MANIFEST["documents"]}
DOC_SHORTNAMES = {d["doc_id"]: d["short_name"] for d in MANIFEST["documents"]}


class _StubQuery:
    def __init__(self, doc_map: Dict[str, str]):
        self._doc_map = doc_map
        self._target = None

    def filter(self, expr):
        # Extract RHS literal from SQLAlchemy BinaryExpression (Document.id == doc_id).
        self._target = getattr(getattr(expr, "right", None), "value", None)
        return self

    def first(self):
        if self._target in self._doc_map:
            return SimpleNamespace(id=self._target, filename=self._doc_map[self._target])
        return None


class _StubDB:
    """In-memory stub replacing SQLAlchemy Session for Document filename lookup."""

    def __init__(self, doc_map: Dict[str, str]):
        self._doc_map = doc_map

    def query(self, _model):
        return _StubQuery(self._doc_map)


STUB_DB = _StubDB(DOC_FILENAMES)


def _load_gold() -> List[Dict[str, Any]]:
    rows = []
    with (EVAL_DIR / "gold.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _retrieve_semantic_only(query: str, document_id: str) -> List[Dict[str, Any]]:
    """
    Config 1: Semantic only (raw cosine similarity BEFORE lexical boost).
    Mirrors search_chunks() initial fetch (k=40), threshold (0.05), and
    document_id filter, but skips _apply_lexical_boost, BM25, and reranker.
    """
    raw = faiss_service.search(query_text=query, k=40)
    filtered = [
        dict(r)
        for r in raw
        if r.get("document_id") == document_id
        and r.get("similarity_score", 0.0) >= settings.SIMILARITY_THRESHOLD
    ]
    filtered.sort(key=lambda c: c.get("similarity_score", 0.0), reverse=True)
    return filtered


def _retrieve_bm25_only(query: str, document_id: str) -> List[Dict[str, Any]]:
    """
    Config 2: BM25 only across ALL chunks of the target document_id.
    Mirrors agent_tools.keyword_search() (whole-document BM25 pool rather than
    the FAISS-shortlisted pool) and sorts strictly by bm25_score descending.
    """
    all_chunks = faiss_service.get_all_chunks_metadata()
    doc_chunks = [dict(c) for c in all_chunks if c.get("document_id") == document_id]
    if not doc_chunks:
        return []
    bm25_service.rerank_with_bm25(query, doc_chunks)
    doc_chunks.sort(key=lambda c: c.get("bm25_score", 0.0), reverse=True)
    return doc_chunks[: settings.TOP_K_RESULTS]


def _retrieve_hybrid_no_rerank(query: str, document_id: str) -> List[Dict[str, Any]]:
    """
    Config 3: Hybrid without cross-encoder reranker (calls search_chunks_fast directly).
    Includes FAISS k=40 + SIMILARITY_THRESHOLD + document_id filter + lexical boost + BM25.
    """
    return retrieval_service.search_chunks_fast(
        query=query,
        db=STUB_DB,
        k=settings.TOP_K_RESULTS,
        document_id=document_id,
    )


def _retrieve_hybrid_rerank(query: str, document_id: str) -> List[Dict[str, Any]]:
    """
    Config 4 (default): Hybrid with cross-encoder reranking (calls search_chunks directly).
    Note: reranker_service.rerank evaluates MAX_CANDIDATES=10 and returns RERANKER_TOP_N=8,
    so recall@10 is capped at 8 returned chunks.
    """
    return retrieval_service.search_chunks(
        query=query,
        db=STUB_DB,
        k=settings.TOP_K_RESULTS,
        document_id=document_id,
    )


CONFIGS: List[tuple[str, str, Callable[[str, str], List[Dict[str, Any]]]]] = [
    ("semantic_only", "1. Semantic only (raw cosine, pre-boost)", _retrieve_semantic_only),
    ("bm25_only", "2. BM25 only (all doc chunks)", _retrieve_bm25_only),
    ("hybrid_no_rerank", "3. Hybrid (no reranker)", _retrieve_hybrid_no_rerank),
    ("hybrid_rerank", "4. Hybrid + cross-encoder rerank (default)", _retrieve_hybrid_rerank),
]


def _check_offline_refusal_gates(query: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Apply DocuMind's EXACT offline refusal gates from app/services/agent_service.py:
      - Gate #1: empty chunks
      - Gate #2: _best_score(chunks) < AGENT_CONFIDENCE_THRESHOLD (0.25)
      - Gate #2.5: not _has_topical_match(query, chunks) (STRONG_TOPICAL_BYPASS=1.5 disables bypass)
    LLM-dependent gates (#3 hedging, #4 grounding) are NOT run offline (marked VERIFY).
    """
    if not chunks:
        return {"refused": True, "gate": "gate_1_empty_chunks", "best_score": 0.0, "topical_match": False}
    best = agent_service._best_score(chunks)
    if best < agent_service.AGENT_CONFIDENCE_THRESHOLD:
        return {"refused": True, "gate": "gate_2_confidence_floor", "best_score": round(best, 4), "topical_match": None}
    topical = agent_service._has_topical_match(query, chunks)
    if not topical:
        return {"refused": True, "gate": "gate_2_5_topical_match", "best_score": round(best, 4), "topical_match": False}
    return {"refused": False, "gate": "passed_offline_gates", "best_score": round(best, 4), "topical_match": True}


def _aggregate_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    if not records:
        return {}
    keys = [
        "recall@1", "recall@3", "recall@5", "recall@10",
        "recall_strict@1", "recall_strict@3", "recall_strict@5", "recall_strict@10",
        "precision@3", "precision@5", "mrr", "ndcg@10", "latency_ms",
    ]
    agg = {k: float(sum(r[k] for r in records) / len(records)) for k in keys}
    agg["n"] = len(records)
    return agg


def _fmt(v: float) -> str:
    return f"{v:.3f}"


def _build_markdown(results: Dict[str, Any]) -> str:
    totals = MANIFEST["totals"]
    corpus_line = f"Corpus: {totals['documents']} docs, {totals['total_pages']} pages ({totals['non_empty_pages']} non-empty), {totals['total_chunks']} chunks"
    lines = [
        "# DocuMind Retrieval Evaluation Results",
        "",
        "## Setup & Important Caveats",
        f"- **{corpus_line}** (fresh `eval/index/` built with current `chunk_by_sections`, `CHUNK_SIZE=600`, `CHUNK_OVERLAP=200`).",
        "- **Deployed index note:** The existing `data/` index (untouched) holds 319 page-level chunks across 2 documents. These results measure the **current pipeline**, not the deployed `data/` index.",
        "- **Direct retrieval calls (NOT `/api/ask` agent):** Evaluates `faiss_service.search`, `bm25_service.rerank_with_bm25`, `retrieval_service.search_chunks_fast`, and `retrieval_service.search_chunks` directly. The LangGraph agent in `/api/ask` routes `vector_search` to `search_chunks_fast` (no reranker) and only reranks on fallback.",
        "- **Scoping & query:** Every query is scoped to its single `document_id` with `k=TOP_K_RESULTS=20` and uses the **raw query** (no LLM query rewriting).",
        "- **Config 1 (`semantic_only`):** Calls `faiss_service.search(k=40)`, filters by `SIMILARITY_THRESHOLD=0.05` and `document_id`, using raw cosine similarity **before** `_apply_lexical_boost`.",
        "- **Config 2 (`bm25_only`):** Runs `bm25_service.rerank_with_bm25` over **all chunks of the target `document_id`** (matching `agent_tools.keyword_search`), sorted strictly by `bm25_score` descending. Chosen over FAISS-shortlisted BM25 so it measures true standalone lexical retrieval.",
        "- **Config 4 (`hybrid_rerank`) `recall@10` cap:** `reranker_service.rerank()` evaluates `MAX_CANDIDATES=10` and returns `RERANKER_TOP_N=8` chunks, so **`recall@10` for Config 4 is capped at 8 results**.",
        "- **Small-document caveat:** `batch28_curriculum` (30 chunks), `orbitmind_proposal` (22 chunks), and `anomaly2_b` (24 chunks) make `recall@5` easy by construction. Treat **`rbi_annual_report` (3,319 chunks) as the headline benchmark**.",
        "- **Gold set:** Frozen `eval/gold.jsonl` (48 answerable + 16 unanswerable = 64 queries; SHA-256 `ddcf5b1b9e175bb24837e2731ee0f027494ee3285dab27c4375b162e55edd167`). Hindi queries skipped (no Hindi document exists).",
        "",
    ]

    def table_block(title: str, rows_dict: Dict[str, Dict[str, float]], subset_note: str) -> None:
        lines.append(f"## {title}")
        lines.append(f"*{corpus_line} | {subset_note}*")
        lines.append("")
        lines.append("| Config | N | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cfg_key, cfg_label, _ in CONFIGS:
            m = rows_dict[cfg_key]
            r10_str = f"{m['recall@10']:.3f}" + ("*" if cfg_key == "hybrid_rerank" else "")
            lines.append(
                f"| {cfg_label} | {m['n']} | {_fmt(m['recall@1'])} | {_fmt(m['recall@3'])} | "
                f"{_fmt(m['recall@5'])} | {r10_str} | {_fmt(m['recall_strict@5'])} | "
                f"{_fmt(m['precision@3'])} | {_fmt(m['precision@5'])} | {_fmt(m['mrr'])} | "
                f"{_fmt(m['ndcg@10'])} | {m['latency_ms']:.1f} |"
            )
        lines.append("")
        lines.append("*`R@10*` for Config 4 (`hybrid_rerank`) is capped at 8 returned chunks (`RERANKER_TOP_N=8`).")
        lines.append("")

    # Headline RBI first, then Overall
    table_block("Headline: RBI Annual Report Only", results["by_document"]["rbi_annual_report"], "RBI Annual Report (3,319 chunks, 318 pages, 24 answerable queries)")
    table_block("Overall (All 4 Documents)", results["overall"], "All 4 documents (48 answerable queries)")

    lines.append("## Per-Document Breakdown (Other 3 Small Documents)")
    lines.append(f"*{corpus_line}*")
    lines.append("")
    for d in MANIFEST["documents"]:
        sn = d["short_name"]
        if sn == "rbi_annual_report":
            continue
        table_block(
            f"Document: `{sn}`",
            results["by_document"][sn],
            f"{d['total_pages']} pages, {d['chunk_count']} chunks, {results['by_document'][sn]['hybrid_rerank']['n']} answerable queries (small-doc caveat applies)",
        )

    lines.append("## By Query Type (Overall, N=48)")
    lines.append(f"*{corpus_line}*")
    lines.append("")
    for qt in ("direct_lookup", "paraphrased", "multi_part", "numeric_exact"):
        lines.append(f"### Query Type: `{qt}` (N={results['by_type'][qt]['hybrid_rerank']['n']})")
        lines.append("")
        lines.append("| Config | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cfg_key, cfg_label, _ in CONFIGS:
            m = results["by_type"][qt][cfg_key]
            r10_str = f"{m['recall@10']:.3f}" + ("*" if cfg_key == "hybrid_rerank" else "")
            lines.append(
                f"| {cfg_label} | {_fmt(m['recall@1'])} | {_fmt(m['recall@3'])} | "
                f"{_fmt(m['recall@5'])} | {r10_str} | {_fmt(m['recall_strict@5'])} | "
                f"{_fmt(m['precision@3'])} | {_fmt(m['precision@5'])} | {_fmt(m['mrr'])} | "
                f"{_fmt(m['ndcg@10'])} | {m['latency_ms']:.1f} |"
            )
        lines.append("")

    # Bootstrap 95% CIs
    lines.append("## Bootstrap 95% Confidence Intervals (10,000 resamples, seed=42)")
    lines.append(f"*{corpus_line}*")
    lines.append("")
    for scope_label, scope_key in [("RBI Annual Report (N=24, headline)", "rbi"), ("Overall (N=48)", "overall")]:
        lines.append(f"### {scope_label}")
        lines.append("")
        lines.append("| Config | Recall@5 [95% CI] | MRR [95% CI] |")
        lines.append("|---|---|---|")
        for cfg_key, cfg_label, _ in CONFIGS:
            r5 = results["bootstrap"][scope_key][cfg_key]["recall@5"]
            mr = results["bootstrap"][scope_key][cfg_key]["mrr"]
            lines.append(
                f"| {cfg_label} | {r5['mean']:.3f} [{r5['ci_low']:.3f}, {r5['ci_high']:.3f}] | "
                f"{mr['mean']:.3f} [{mr['ci_low']:.3f}, {mr['ci_high']:.3f}] |"
            )
        lines.append("")

    # Paired bootstrap hybrid vs hybrid+rerank
    lines.append("## Paired Bootstrap: Hybrid (No Rerank) vs. Hybrid + Rerank")
    lines.append("Difference defined as `hybrid_rerank - hybrid_no_rerank` (positive favors reranker).")
    lines.append("")
    for scope_label, scope_key in [("RBI Annual Report (N=24, headline)", "rbi"), ("Overall (N=48)", "overall")]:
        lines.append(f"### {scope_label}")
        lines.append("")
        lines.append("| Metric | Mean Diff | 95% CI | Two-sided p | Significant (α=0.05)? |")
        lines.append("|---|---:|---|---:|---|")
        for mk in ("recall@1", "recall@5", "precision@5", "mrr", "ndcg@10"):
            pb = results["paired_bootstrap"][scope_key][mk]
            sig = "Yes" if pb["significant"] else "**No (not significant)**"
            lines.append(
                f"| `{mk}` | {pb['mean_diff']:+.3f} | [{pb['ci_low']:+.3f}, {pb['ci_high']:+.3f}] | {pb['p_value']:.4f} | {sig} |"
            )
        lines.append("")

    # Unanswerable refusal gates (offline only!)
    lines.append("## Unanswerable Queries & Offline Refusal Gates")
    lines.append(
        "Evaluated using DocuMind's exact **offline** refusal gates from `app/services/agent_service.py`: "
        "Gate #1 (empty chunks), Gate #2 (`best_score < 0.25`), and Gate #2.5 (`_has_topical_match`, bypass disabled at `1.5`)."
    )
    lines.append("")
    lines.append("> **VERIFY:** LLM-dependent refusal gates — Gate #3 (`_is_hedging` / `has_answer=False`) and Gate #4 (`_grounding_gate`: who-evasion + qualifier-distance date check) — plus LangGraph router behavior cannot run without `GROQ_API_KEY`. Full end-to-end `/api/ask` refusal rates are therefore **VERIFY**.")
    lines.append("")
    lines.append("| Config | Unans Set | Refused / Total | Refusal Rate (Recall) | Precision | False Refusal Rate (Answerable) | Gate Breakdown (Unans) |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for cfg_key in ("hybrid_no_rerank", "hybrid_rerank"):
        for subset_key, subset_label in [
            ("all_unanswerable", "All (N=16)"),
            ("original", "Original (N=10)"),
            ("near_miss", "Near-miss (N=6)"),
        ]:
            rf = results["refusal_gates"][cfg_key][subset_key]
            bd = ", ".join(f"{g}:{c}" for g, c in sorted(rf["gate_counts_unans"].items()))
            lines.append(
                f"| `{cfg_key}` | {subset_label} | {rf['tp']}/{rf['tp']+rf['fn']} | "
                f"{rf['refusal_rate']:.3f} | {rf['refusal_precision']:.3f} | "
                f"{rf['false_refusal_rate']:.3f} ({rf['fp']}/{rf['fp']+rf['tn']}) | {bd} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    gold = _load_gold()
    answerable = [r for r in gold if r["answerable"]]
    unanswerable = [r for r in gold if not r["answerable"]]

    # Precompute total relevant chunks per answerable query across its target document
    # (for corpus-based binary IDCG@10).
    all_meta = faiss_service.get_all_chunks_metadata()
    doc_chunk_texts: Dict[str, List[str]] = collections.defaultdict(list)
    for m in all_meta:
        doc_chunk_texts[m["document_id"]].append(m["text"])

    total_rel_by_qid: Dict[str, int] = {}
    for row in answerable:
        span_texts = [sp["text"] for sp in row["spans"]]
        ctexts = doc_chunk_texts[row["document_id"]]
        rel_cnt = sum(
            1 for ct in ctexts if metrics.matched_span_indices(ct, span_texts)
        )
        total_rel_by_qid[row["id"]] = rel_cnt

    # Warm up models once so cold start never inflates latency of query 0.
    print("Warming up embedding model, FAISS index, and cross-encoder reranker...")
    with contextlib.redirect_stdout(io.StringIO()):
        _ = embedding_service.get_embedding("warmup query")
        _ = faiss_service.search("warmup query", k=5)
        _ = reranker_service.rerank("warmup query", [{"text": "warmup chunk", "similarity_score": 0.5}], top_n=1)
    print("Warmup complete. Running evaluation on 64 gold queries x 4 configs...")

    per_config_answerable: Dict[str, List[Dict[str, Any]]] = {}
    per_config_unanswerable: Dict[str, List[Dict[str, Any]]] = {}
    per_config_refusal_flags: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for cfg_key, cfg_label, fn in CONFIGS:
        print(f"\n--- Running {cfg_label} ---")
        ans_records = []
        unans_records = []
        gate_by_qid = {}

        for row in gold:
            qid = row["id"]
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                chunks = fn(row["query"], row["document_id"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            gate = _check_offline_refusal_gates(row["query"], chunks)
            gate_by_qid[qid] = gate

            compact_chunks = [
                {
                    "rank": idx + 1,
                    "page_number": c.get("page_number"),
                    "section_name": c.get("section_name"),
                    "similarity_score": c.get("similarity_score"),
                    "bm25_score": c.get("bm25_score"),
                    "hybrid_score": c.get("hybrid_score"),
                    "reranker_score": c.get("reranker_score"),
                    "text": c.get("text", ""),
                }
                for idx, c in enumerate(chunks[:10])
            ]

            if row["answerable"]:
                span_texts = [sp["text"] for sp in row["spans"]]
                q_metrics = metrics.evaluate_query_ranking(
                    [c.get("text", "") for c in chunks],
                    span_texts,
                    total_relevant_in_doc=total_rel_by_qid[qid],
                )
                hit_indices = [
                    sorted(metrics.matched_span_indices(c.get("text", ""), span_texts))
                    for c in chunks[:10]
                ]
                for cc, hi in zip(compact_chunks, hit_indices):
                    cc["matched_spans"] = hi
                ans_records.append({
                    "id": qid,
                    "document": row["document"],
                    "document_id": row["document_id"],
                    "query_type": row["query_type"],
                    "query": row["query"],
                    "spans": row["spans"],
                    "total_relevant_in_doc": total_rel_by_qid[qid],
                    "num_returned": len(chunks),
                    "latency_ms": elapsed_ms,
                    "offline_gate": gate,
                    "retrieved_top10": compact_chunks,
                    **q_metrics,
                })
            else:
                unans_records.append({
                    "id": qid,
                    "document": row["document"],
                    "document_id": row["document_id"],
                    "unanswerable_kind": row.get("unanswerable_kind", "original"),
                    "query": row["query"],
                    "num_returned": len(chunks),
                    "latency_ms": elapsed_ms,
                    "offline_gate": gate,
                    "retrieved_top10": compact_chunks,
                })

        per_config_answerable[cfg_key] = ans_records
        per_config_unanswerable[cfg_key] = unans_records
        per_config_refusal_flags[cfg_key] = gate_by_qid

        agg_all = _aggregate_metrics(ans_records)
        agg_rbi = _aggregate_metrics([r for r in ans_records if r["document"] == "rbi_annual_report"])
        print(
            f"  Overall (N={agg_all['n']}): R@5={agg_all['recall@5']:.3f} MRR={agg_all['mrr']:.3f} "
            f"nDCG@10={agg_all['ndcg@10']:.3f} ms={agg_all['latency_ms']:.1f}"
        )
        print(
            f"  RBI     (N={agg_rbi['n']}): R@5={agg_rbi['recall@5']:.3f} MRR={agg_rbi['mrr']:.3f} "
            f"nDCG@10={agg_rbi['ndcg@10']:.3f} ms={agg_rbi['latency_ms']:.1f}"
        )

    # Aggregations
    overall = {k: _aggregate_metrics(per_config_answerable[k]) for k, _, _ in CONFIGS}
    by_document: Dict[str, Dict[str, Dict[str, float]]] = {}
    for d in MANIFEST["documents"]:
        sn = d["short_name"]
        by_document[sn] = {
            k: _aggregate_metrics([r for r in per_config_answerable[k] if r["document"] == sn])
            for k, _, _ in CONFIGS
        }
    by_type: Dict[str, Dict[str, Dict[str, float]]] = {}
    for qt in ("direct_lookup", "paraphrased", "multi_part", "numeric_exact"):
        by_type[qt] = {
            k: _aggregate_metrics([r for r in per_config_answerable[k] if r["query_type"] == qt])
            for k, _, _ in CONFIGS
        }

    # Bootstrap 95% CIs
    bootstrap: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {"overall": {}, "rbi": {}}
    for scope_key, pred in [("overall", lambda r: True), ("rbi", lambda r: r["document"] == "rbi_annual_report")]:
        for cfg_key, _, _ in CONFIGS:
            recs = [r for r in per_config_answerable[cfg_key] if pred(r)]
            bootstrap[scope_key][cfg_key] = {}
            for mk in ("recall@5", "mrr"):
                mean, lo, hi = metrics.bootstrap_ci([r[mk] for r in recs], n_boot=10000, seed=42)
                bootstrap[scope_key][cfg_key][mk] = {"mean": mean, "ci_low": lo, "ci_high": hi}

    # Paired bootstrap: hybrid_no_rerank vs hybrid_rerank
    paired_bootstrap: Dict[str, Dict[str, Dict[str, Any]]] = {"overall": {}, "rbi": {}}
    for scope_key, pred in [("overall", lambda r: True), ("rbi", lambda r: r["document"] == "rbi_annual_report")]:
        a_recs = [r for r in per_config_answerable["hybrid_no_rerank"] if pred(r)]
        b_recs = [r for r in per_config_answerable["hybrid_rerank"] if pred(r)]
        assert [r["id"] for r in a_recs] == [r["id"] for r in b_recs]
        for mk in ("recall@1", "recall@5", "precision@5", "mrr", "ndcg@10"):
            paired_bootstrap[scope_key][mk] = metrics.paired_bootstrap_diff(
                [r[mk] for r in a_recs],
                [r[mk] for r in b_recs],
                n_boot=10000,
                seed=42,
            )

    # Offline refusal metrics
    refusal_summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for cfg_key in ("hybrid_no_rerank", "hybrid_rerank"):
        refusal_summary[cfg_key] = {}
        ans_flags = [per_config_refusal_flags[cfg_key][r["id"]]["refused"] for r in answerable]
        for subset_key, u_filter in [
            ("all_unanswerable", lambda r: True),
            ("original", lambda r: r.get("unanswerable_kind", "original") == "original"),
            ("near_miss", lambda r: r.get("unanswerable_kind") == "near_miss"),
        ]:
            u_sub = [r for r in unanswerable if u_filter(r)]
            u_flags = [per_config_refusal_flags[cfg_key][r["id"]]["refused"] for r in u_sub]
            m = metrics.refusal_metrics(
                [True] * len(u_sub) + [False] * len(answerable),
                u_flags + ans_flags,
            )
            gate_counts = collections.Counter(
                per_config_refusal_flags[cfg_key][r["id"]]["gate"] for r in u_sub
            )
            m["gate_counts_unans"] = dict(gate_counts)
            refusal_summary[cfg_key][subset_key] = m

    results = {
        "corpus": MANIFEST["totals"],
        "chunking": MANIFEST["chunking"],
        "settings": {
            "TOP_K_RESULTS": settings.TOP_K_RESULTS,
            "SIMILARITY_THRESHOLD": settings.SIMILARITY_THRESHOLD,
            "RERANKER_TOP_N": settings.RERANKER_TOP_N,
            "RERANKER_MAX_CANDIDATES": 10,
            "FAISS_WEIGHT": bm25_service.FAISS_WEIGHT,
            "BM25_WEIGHT": bm25_service.BM25_WEIGHT,
            "AGENT_CONFIDENCE_THRESHOLD": agent_service.AGENT_CONFIDENCE_THRESHOLD,
            "STRONG_TOPICAL_BYPASS": agent_service.STRONG_TOPICAL_BYPASS,
            "OVERLAP_THRESHOLD": metrics.DEFAULT_OVERLAP_THRESHOLD,
        },
        "overall": overall,
        "by_document": by_document,
        "by_type": by_type,
        "bootstrap": bootstrap,
        "paired_bootstrap": paired_bootstrap,
        "refusal_gates": refusal_summary,
        "per_query_answerable": per_config_answerable,
        "per_query_unanswerable": per_config_unanswerable,
    }

    (EVAL_DIR / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (EVAL_DIR / "results.md").write_text(_build_markdown(results), encoding="utf-8")
    print("\nSaved eval/results.json and eval/results.md")


if __name__ == "__main__":
    main()
