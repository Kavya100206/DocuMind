"""
Test candidate_k override (40, 200, 1000) via runtime monkeypatching ONLY.

Does NOT modify any project file or default setting.
Verifies frozen eval/gold.jsonl SHA-256 before and after running.
Runs a full warmup pass (embedding, FAISS, reranker) before timing.
Saves eval/fix_results.json and eval/fix_results.md.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List

# Safe offline env overrides BEFORE importing app.*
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

EXPECTED_GOLD_SHA256 = "ddcf5b1b9e175bb24837e2731ee0f027494ee3285dab27c4375b162e55edd167"
GOLD_PATH = EVAL_DIR / "gold.jsonl"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _verify_gold_hash(label: str) -> str:
    actual = _sha256(GOLD_PATH)
    assert actual == EXPECTED_GOLD_SHA256, (
        f"Gold set hash mismatch ({label}): expected {EXPECTED_GOLD_SHA256}, got {actual}"
    )
    print(f"Verified eval/gold.jsonl SHA-256 ({label}): {actual}")
    return actual


from app.config.settings import settings  # noqa: E402

EVAL_VECTOR_STORE_PATH = EVAL_DIR / "index" / "faiss_index"
DATA_DIR = REPO_ROOT / "data"
assert EVAL_VECTOR_STORE_PATH.resolve().parent != DATA_DIR.resolve(), (
    "Refusing to point VECTOR_STORE_PATH at data/"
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
CANDIDATE_KS = (40, 200, 1000)


class _StubQuery:
    def __init__(self, doc_map: Dict[str, str]):
        self._doc_map = doc_map
        self._target = None

    def filter(self, expr):
        self._target = getattr(getattr(expr, "right", None), "value", None)
        return self

    def first(self):
        if self._target in self._doc_map:
            return SimpleNamespace(id=self._target, filename=self._doc_map[self._target])
        return None


class _StubDB:
    def __init__(self, doc_map: Dict[str, str]):
        self._doc_map = doc_map

    def query(self, _model):
        return _StubQuery(self._doc_map)


STUB_DB = _StubDB(DOC_FILENAMES)


@contextlib.contextmanager
def _override_faiss_k(candidate_k: int):
    """Runtime monkeypatch overriding the k argument passed to faiss_service.search."""
    orig_search = faiss_service.search

    def _patched_search(query_text: str, k: int = 5):
        return orig_search(query_text=query_text, k=candidate_k)

    faiss_service.search = _patched_search
    try:
        yield
    finally:
        faiss_service.search = orig_search


def _load_gold() -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in GOLD_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _retrieve_semantic_only(query: str, document_id: str) -> List[Dict[str, Any]]:
    raw = faiss_service.search(query_text=query, k=40)  # overridden by monkeypatch
    filtered = [
        dict(r)
        for r in raw
        if r.get("document_id") == document_id
        and r.get("similarity_score", 0.0) >= settings.SIMILARITY_THRESHOLD
    ]
    filtered.sort(key=lambda c: c.get("similarity_score", 0.0), reverse=True)
    return filtered


def _retrieve_bm25_only(query: str, document_id: str) -> List[Dict[str, Any]]:
    all_chunks = faiss_service.get_all_chunks_metadata()
    doc_chunks = [dict(c) for c in all_chunks if c.get("document_id") == document_id]
    if not doc_chunks:
        return []
    bm25_service.rerank_with_bm25(query, doc_chunks)
    doc_chunks.sort(key=lambda c: c.get("bm25_score", 0.0), reverse=True)
    return doc_chunks[: settings.TOP_K_RESULTS]


def _retrieve_hybrid_no_rerank(query: str, document_id: str) -> List[Dict[str, Any]]:
    return retrieval_service.search_chunks_fast(
        query=query,
        db=STUB_DB,
        k=settings.TOP_K_RESULTS,
        document_id=document_id,
    )


def _retrieve_hybrid_rerank(query: str, document_id: str) -> List[Dict[str, Any]]:
    return retrieval_service.search_chunks(
        query=query,
        db=STUB_DB,
        k=settings.TOP_K_RESULTS,
        document_id=document_id,
    )


def _offline_gate(query: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not chunks:
        return {"refused": True, "gate": "gate_1_empty_chunks", "best_score": 0.0}
    best = agent_service._best_score(chunks)
    if best < agent_service.AGENT_CONFIDENCE_THRESHOLD:
        return {"refused": True, "gate": "gate_2_confidence_floor", "best_score": round(best, 4)}
    if not agent_service._has_topical_match(query, chunks):
        return {"refused": True, "gate": "gate_2_5_topical_match", "best_score": round(best, 4)}
    return {"refused": False, "gate": "passed_offline_gates", "best_score": round(best, 4)}


def _agg(records: List[Dict[str, Any]]) -> Dict[str, float]:
    keys = [
        "recall@1", "recall@3", "recall@5", "recall@10",
        "recall_strict@5", "precision@3", "precision@5",
        "mrr", "ndcg@10", "latency_ms", "num_returned",
    ]
    out = {k: float(sum(r[k] for r in records) / len(records)) for k in keys}
    out["n"] = len(records)
    return out


def _eval_one(
    label: str,
    gold: List[Dict[str, Any]],
    total_rel_by_qid: Dict[str, int],
    fn: Callable[[str, str], List[Dict[str, Any]]],
    candidate_k: int | None,
) -> Dict[str, Any]:
    answerable_recs = []
    unanswerable_recs = []
    gates_by_qid = {}

    ctx = _override_faiss_k(candidate_k) if candidate_k is not None else contextlib.nullcontext()
    with ctx:
        for row in gold:
            qid = row["id"]
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                chunks = fn(row["query"], row["document_id"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            gate = _offline_gate(row["query"], chunks)
            gates_by_qid[qid] = gate

            if row["answerable"]:
                span_texts = [sp["text"] for sp in row["spans"]]
                qm = metrics.evaluate_query_ranking(
                    [c.get("text", "") for c in chunks],
                    span_texts,
                    total_relevant_in_doc=total_rel_by_qid[qid],
                )
                answerable_recs.append({
                    "id": qid,
                    "document": row["document"],
                    "query_type": row["query_type"],
                    "num_returned": len(chunks),
                    "latency_ms": elapsed_ms,
                    "offline_gate": gate,
                    **qm,
                })
            else:
                unanswerable_recs.append({
                    "id": qid,
                    "document": row["document"],
                    "unanswerable_kind": row.get("unanswerable_kind", "original"),
                    "num_returned": len(chunks),
                    "latency_ms": elapsed_ms,
                    "offline_gate": gate,
                })

    rbi = [r for r in answerable_recs if r["document"] == "rbi_annual_report"]
    small3 = [r for r in answerable_recs if r["document"] != "rbi_annual_report"]
    by_doc = {
        d["short_name"]: _agg([r for r in answerable_recs if r["document"] == d["short_name"]])
        for d in MANIFEST["documents"]
    }

    # Offline refusal summary
    ans_flags = [r["offline_gate"]["refused"] for r in answerable_recs]
    refusal = {}
    for sk, pred in [
        ("all_unanswerable", lambda u: True),
        ("original", lambda u: u.get("unanswerable_kind", "original") == "original"),
        ("near_miss", lambda u: u.get("unanswerable_kind") == "near_miss"),
    ]:
        u_sub = [u for u in unanswerable_recs if pred(u)]
        u_flags = [u["offline_gate"]["refused"] for u in u_sub]
        rm = metrics.refusal_metrics([True] * len(u_sub) + [False] * len(answerable_recs), u_flags + ans_flags)
        rm["gate_counts_unans"] = dict(collections.Counter(u["offline_gate"]["gate"] for u in u_sub))
        rm["gate_counts_ans_refused"] = dict(
            collections.Counter(r["offline_gate"]["gate"] for r in answerable_recs if r["offline_gate"]["refused"])
        )
        refusal[sk] = rm

    print(
        f"  [{label:26s}] ALL R@5={_agg(answerable_recs)['recall@5']:.3f} MRR={_agg(answerable_recs)['mrr']:.3f} | "
        f"RBI R@5={_agg(rbi)['recall@5']:.3f} MRR={_agg(rbi)['mrr']:.3f} | "
        f"Small3 R@5={_agg(small3)['recall@5']:.3f} ret={_agg(small3)['num_returned']:.1f} | "
        f"ms={_agg(answerable_recs)['latency_ms']:.1f} | "
        f"FP={refusal['all_unanswerable']['fp']}/{len(answerable_recs)}"
    )
    return {
        "overall": _agg(answerable_recs),
        "rbi": _agg(rbi),
        "small3": _agg(small3),
        "by_document": by_doc,
        "refusal": refusal,
        "per_query_answerable": answerable_recs,
        "per_query_unanswerable": unanswerable_recs,
    }


def _paired_subset(base: Dict[str, Any], alt: Dict[str, Any], pred: Callable[[Dict[str, Any]], bool]) -> Dict[str, Any]:
    a = [r for r in base["per_query_answerable"] if pred(r)]
    b = [r for r in alt["per_query_answerable"] if pred(r)]
    assert [r["id"] for r in a] == [r["id"] for r in b]
    return {
        mk: metrics.paired_bootstrap_diff([r[mk] for r in a], [r[mk] for r in b], n_boot=10000, seed=42)
        for mk in ("recall@5", "mrr", "ndcg@10")
    }


def _build_md(data: Dict[str, Any]) -> str:
    totals = MANIFEST["totals"]
    corpus_line = f"Corpus: {totals['documents']} docs, {totals['total_pages']} pages ({totals['non_empty_pages']} non-empty), {totals['total_chunks']} chunks"
    lines = [
        "# Candidate-k Override Experiment (`eval/run_fix.py`)",
        "",
        "## Method & Safety",
        f"- **{corpus_line}** (isolated `eval/index/`, `data/` untouched).",
        f"- **Frozen gold set verified before and after:** `SHA-256 = {data['gold_sha256_before']}` (unchanged).",
        "- **Runtime monkeypatch only:** Overrode `faiss_service.search(..., k=candidate_k)` inside `eval/run_fix.py` (`candidate_k` ∈ `{40, 200, 1000}`). No project code or default setting was changed.",
        "- **Warmup:** 5 full warmup passes across embedding model, FAISS index, and cross-encoder reranker ran *before* timing began. Latency is reported after warmup (note: Apple MPS GPU scheduling still adds minor jitter, so compare relative order rather than single milliseconds).",
        "- **Baseline `semantic_only` cap check:** **YES** — `eval/run_eval.py:111` called `faiss_service.search(query_text=query, k=40)`, matching `app/services/retrieval_service.py:273` (`search_chunks()`).",
        "- **Additional code finding:** In `app/services/retrieval_service.py:492-493`, `search_chunks_fast()` executes `search_k = 40 if k <= 10 else k`. When `eval/run_eval.py` passed `k=settings.TOP_K_RESULTS=20`, `hybrid_no_rerank` actually fetched only **20** global FAISS candidates instead of 40! Below, `k=40` forces true apples-to-apples `candidate_k=40`, and `hybrid_no_rerank_orig_k20` preserves the exact unpatched Stage 4 baseline.",
        "- **`R@10*` note:** `reranker_service.rerank()` returns at most `RERANKER_TOP_N=8` chunks, so `R@10*` for `hybrid_rerank` is capped at 8 results at every `candidate_k`.",
        "",
    ]

    def scope_table(title: str, scope_key: str, note: str) -> None:
        lines.append(f"## {title}")
        lines.append(f"*{corpus_line} | {note}*")
        lines.append("")
        lines.append("| Config | `cand_k` | N | Avg Ret | R@1 | R@3 | R@5 | R@10* | R@5 strict | P@3 | P@5 | MRR | nDCG@10 | Avg ms |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        order = [
            ("bm25_only", "all_doc"),
            ("hybrid_no_rerank_orig_k20", "20 (orig)"),
            ("semantic_only_k40", "40"),
            ("semantic_only_k200", "200"),
            ("semantic_only_k1000", "1000"),
            ("hybrid_no_rerank_k40", "40"),
            ("hybrid_no_rerank_k200", "200"),
            ("hybrid_no_rerank_k1000", "1000"),
            ("hybrid_rerank_k40", "40"),
            ("hybrid_rerank_k200", "200"),
            ("hybrid_rerank_k1000", "1000"),
        ]
        for key, ck in order:
            m = data["runs"][key][scope_key]
            r10 = f"{m['recall@10']:.3f}" + ("*" if key.startswith("hybrid_rerank") else "")
            lines.append(
                f"| `{key}` | {ck} | {m['n']} | {m['num_returned']:.1f} | "
                f"{m['recall@1']:.3f} | {m['recall@3']:.3f} | {m['recall@5']:.3f} | {r10} | "
                f"{m['recall_strict@5']:.3f} | {m['precision@3']:.3f} | {m['precision@5']:.3f} | "
                f"{m['mrr']:.3f} | {m['ndcg@10']:.3f} | {m['latency_ms']:.1f} |"
            )
        lines.append("")

    scope_table("Headline: RBI Annual Report Only", "rbi", "3,319 chunks, 318 pages, N=24")
    scope_table("Overall (All 4 Documents)", "overall", "All 4 docs, N=48")
    scope_table("3 Small Documents Combined", "small3", "batch28 (30c) + orbitmind (22c) + anomaly2_b (24c), N=24")

    lines.append("## Per-Document Breakdown (Small Documents)")
    for d in MANIFEST["documents"]:
        sn = d["short_name"]
        if sn == "rbi_annual_report":
            continue
        lines.append(f"### `{sn}` ({d['total_pages']} pages, {d['chunk_count']} chunks)")
        lines.append("")
        lines.append("| Config | Avg Ret | R@1 | R@5 | R@10* | R@5 strict | P@5 | MRR | nDCG@10 | Avg ms |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for key in (
            "bm25_only",
            "semantic_only_k40", "semantic_only_k200", "semantic_only_k1000",
            "hybrid_no_rerank_k40", "hybrid_no_rerank_k200", "hybrid_no_rerank_k1000",
            "hybrid_rerank_k40", "hybrid_rerank_k200", "hybrid_rerank_k1000",
        ):
            m = data["runs"][key]["by_document"][sn]
            r10 = f"{m['recall@10']:.3f}" + ("*" if key.startswith("hybrid_rerank") else "")
            lines.append(
                f"| `{key}` | {m['num_returned']:.1f} | {m['recall@1']:.3f} | {m['recall@5']:.3f} | "
                f"{r10} | {m['recall_strict@5']:.3f} | {m['precision@5']:.3f} | "
                f"{m['mrr']:.3f} | {m['ndcg@10']:.3f} | {m['latency_ms']:.1f} |"
            )
        lines.append("")

    # Paired bootstrap tables
    lines.append("## Paired Bootstrap Significance Tests (10,000 resamples, seed=42)")
    lines.append("Difference = `second - first`. Plainly marked **not significant** when 95% CI spans 0.")
    lines.append("")
    lines.append("| Comparison (`second - first`) | Scope | Metric | Mean Diff | 95% CI | Two-sided p | Significant (α=0.05)? |")
    lines.append("|---|---|---|---:|---|---:|---|")
    for comp_label, scope_label, comp_dict in data["paired_table_rows"]:
        for mk in ("recall@5", "mrr", "ndcg@10"):
            pb = comp_dict[mk]
            sig = "Yes" if pb["significant"] else "**No (not significant)**"
            lines.append(
                f"| {comp_label} | {scope_label} | `{mk}` | {pb['mean_diff']:+.3f} | "
                f"[{pb['ci_low']:+.3f}, {pb['ci_high']:+.3f}] | {pb['p_value']:.4f} | {sig} |"
            )
    lines.append("")

    # Refusal gates
    lines.append("## Offline Refusal Gates (Gates #1, #2, #2.5; Gates #3/#4 & live `/api/ask` are VERIFY)")
    lines.append("")
    lines.append("| Config | Unans Set | Refused / Total | Refusal Rate | Precision | False Refusals (Answerable) | Gate Breakdown (Unans) |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for key in (
        "hybrid_no_rerank_orig_k20",
        "hybrid_no_rerank_k40", "hybrid_no_rerank_k200", "hybrid_no_rerank_k1000",
        "hybrid_rerank_k40", "hybrid_rerank_k200", "hybrid_rerank_k1000",
    ):
        for sk, sl in [("all_unanswerable", "All (N=16)"), ("original", "Orig (N=10)"), ("near_miss", "Near-miss (N=6)")]:
            rf = data["runs"][key]["refusal"][sk]
            bd = ", ".join(f"{g}:{c}" for g, c in sorted(rf["gate_counts_unans"].items()))
            lines.append(
                f"| `{key}` | {sl} | {rf['tp']}/{rf['tp']+rf['fn']} | {rf['refusal_rate']:.3f} | "
                f"{rf['refusal_precision']:.3f} | {rf['false_refusal_rate']:.3f} ({rf['fp']}/{rf['fp']+rf['tn']}) | {bd} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    sha_before = _verify_gold_hash("before")
    gold = _load_gold()
    answerable = [r for r in gold if r["answerable"]]

    # Precompute doc-level total relevant chunk counts for corpus-based binary IDCG@10.
    all_meta = faiss_service.get_all_chunks_metadata()
    doc_chunk_texts: Dict[str, List[str]] = collections.defaultdict(list)
    for m in all_meta:
        doc_chunk_texts[m["document_id"]].append(m["text"])
    total_rel_by_qid = {
        row["id"]: sum(
            1
            for ct in doc_chunk_texts[row["document_id"]]
            if metrics.matched_span_indices(ct, [sp["text"] for sp in row["spans"]])
        )
        for row in answerable
    }

    # Explicit warmup pass (5 queries) across embedding, FAISS, and reranker BEFORE timing.
    print("Running 5-query warmup pass (embedding, FAISS, reranker)...")
    with contextlib.redirect_stdout(io.StringIO()):
        for wq in (
            "Reserve Bank monetary policy",
            "digital rupee circulation",
            "credits for DSA III",
            "satellite tasking recommendation",
            "isolation forest contamination",
        ):
            _ = embedding_service.get_embedding(wq)
            _ = faiss_service.search(wq, k=200)
            _ = reranker_service.rerank(
                wq,
                [{"text": f"warmup doc about {wq}", "similarity_score": 0.5}] * 10,
                top_n=8,
            )
    print("Warmup complete.\n")

    runs: Dict[str, Any] = {}
    print("Running BM25-only (all doc chunks) and unpatched hybrid_no_rerank (orig k=20)...")
    runs["bm25_only"] = _eval_one("bm25_only", gold, total_rel_by_qid, _retrieve_bm25_only, None)
    runs["hybrid_no_rerank_orig_k20"] = _eval_one(
        "hybrid_no_rerank_orig_k20", gold, total_rel_by_qid, _retrieve_hybrid_no_rerank, None
    )

    for ck in CANDIDATE_KS:
        print(f"\nRunning candidate_k={ck} (monkeypatched faiss_service.search)...")
        runs[f"semantic_only_k{ck}"] = _eval_one(
            f"semantic_only_k{ck}", gold, total_rel_by_qid, _retrieve_semantic_only, ck
        )
        runs[f"hybrid_no_rerank_k{ck}"] = _eval_one(
            f"hybrid_no_rerank_k{ck}", gold, total_rel_by_qid, _retrieve_hybrid_no_rerank, ck
        )
        runs[f"hybrid_rerank_k{ck}"] = _eval_one(
            f"hybrid_rerank_k{ck}", gold, total_rel_by_qid, _retrieve_hybrid_rerank, ck
        )

    is_rbi = lambda r: r["document"] == "rbi_annual_report"
    is_small3 = lambda r: r["document"] != "rbi_annual_report"

    comparisons = [
        ("semantic_only_k200 - semantic_only_k40", "RBI (N=24)", runs["semantic_only_k40"], runs["semantic_only_k200"], is_rbi),
        ("semantic_only_k1000 - semantic_only_k40", "RBI (N=24)", runs["semantic_only_k40"], runs["semantic_only_k1000"], is_rbi),
        ("semantic_only_k200 - semantic_only_k40", "Small3 (N=24)", runs["semantic_only_k40"], runs["semantic_only_k200"], is_small3),
        ("semantic_only_k1000 - semantic_only_k40", "Small3 (N=24)", runs["semantic_only_k40"], runs["semantic_only_k1000"], is_small3),
        ("hybrid_no_rerank_k200 - hybrid_no_rerank_k40", "RBI (N=24)", runs["hybrid_no_rerank_k40"], runs["hybrid_no_rerank_k200"], is_rbi),
        ("hybrid_no_rerank_k1000 - hybrid_no_rerank_k40", "RBI (N=24)", runs["hybrid_no_rerank_k40"], runs["hybrid_no_rerank_k1000"], is_rbi),
        ("hybrid_no_rerank_k200 - hybrid_no_rerank_k40", "Small3 (N=24)", runs["hybrid_no_rerank_k40"], runs["hybrid_no_rerank_k200"], is_small3),
        ("hybrid_no_rerank_k1000 - hybrid_no_rerank_k40", "Small3 (N=24)", runs["hybrid_no_rerank_k40"], runs["hybrid_no_rerank_k1000"], is_small3),
        ("hybrid_rerank_k200 - hybrid_rerank_k40", "RBI (N=24)", runs["hybrid_rerank_k40"], runs["hybrid_rerank_k200"], is_rbi),
        ("hybrid_rerank_k1000 - hybrid_rerank_k40", "RBI (N=24)", runs["hybrid_rerank_k40"], runs["hybrid_rerank_k1000"], is_rbi),
        ("hybrid_rerank_k200 - hybrid_rerank_k40", "Small3 (N=24)", runs["hybrid_rerank_k40"], runs["hybrid_rerank_k200"], is_small3),
        ("hybrid_rerank_k1000 - hybrid_rerank_k40", "Small3 (N=24)", runs["hybrid_rerank_k40"], runs["hybrid_rerank_k1000"], is_small3),
        ("hybrid_no_rerank_orig_k20 - bm25_only", "RBI (N=24)", runs["bm25_only"], runs["hybrid_no_rerank_orig_k20"], is_rbi),
        ("hybrid_no_rerank_k40 - bm25_only", "RBI (N=24)", runs["bm25_only"], runs["hybrid_no_rerank_k40"], is_rbi),
        ("hybrid_rerank_k40 - bm25_only", "RBI (N=24)", runs["bm25_only"], runs["hybrid_rerank_k40"], is_rbi),
    ]

    paired_table_rows = []
    paired_json = {}
    for label, scope_label, base_run, alt_run, pred in comparisons:
        pb = _paired_subset(base_run, alt_run, pred)
        paired_table_rows.append((label, scope_label, pb))
        paired_json[f"{label} | {scope_label}"] = pb

    sha_after = _verify_gold_hash("after")
    assert sha_before == sha_after

    out = {
        "gold_sha256_before": sha_before,
        "gold_sha256_after": sha_after,
        "corpus": MANIFEST["totals"],
        "candidate_ks": list(CANDIDATE_KS),
        "runs": runs,
        "paired_bootstrap": paired_json,
        "paired_table_rows": paired_table_rows,
    }
    json_out = dict(out)
    json_out.pop("paired_table_rows", None)
    (EVAL_DIR / "fix_results.json").write_text(json.dumps(json_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (EVAL_DIR / "fix_results.md").write_text(_build_md(out), encoding="utf-8")
    print("\nSaved eval/fix_results.json and eval/fix_results.md")


if __name__ == "__main__":
    main()
