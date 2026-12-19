"""
Verify real (unpatched) search_chunks() and search_chunks_fast() with
FAISS_CANDIDATE_K=40 and FAISS_CANDIDATE_K=200 against eval/fix_results.json.

No monkeypatching of faiss_service.search is used anywhere.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
GOLD_PATH = EVAL_DIR / "gold.jsonl"
EXPECTED_GOLD_SHA256 = "ddcf5b1b9e175bb24837e2731ee0f027494ee3285dab27c4375b162e55edd167"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_single_value(val: int) -> Dict[str, Any]:
    os.environ["DATABASE_URL"] = "sqlite:///:memory:"
    os.environ["GROQ_API_KEY"] = ""
    os.environ["DEBUG"] = "False"
    os.environ["FAISS_CANDIDATE_K"] = str(val)

    import torch

    torch.set_num_threads(1)
    import faiss

    faiss.omp_set_num_threads(1)

    sys.path.insert(0, str(REPO_ROOT))
    from app.config.settings import settings

    assert settings.FAISS_CANDIDATE_K == val, (
        f"Expected FAISS_CANDIDATE_K={val}, got {settings.FAISS_CANDIDATE_K}"
    )
    settings.VECTOR_STORE_PATH = str(EVAL_DIR / "index" / "faiss_index")

    from app.services import faiss_service, retrieval_service
    from eval import metrics

    manifest = json.loads((EVAL_DIR / "corpus_manifest.json").read_text(encoding="utf-8"))
    doc_filenames = {d["doc_id"]: d["filename"] for d in manifest["documents"]}

    class _StubQuery:
        def __init__(self):
            self._target = None

        def filter(self, expr):
            self._target = getattr(getattr(expr, "right", None), "value", None)
            return self

        def first(self):
            if self._target in doc_filenames:
                return SimpleNamespace(id=self._target, filename=doc_filenames[self._target])
            return None

    class _StubDB:
        def query(self, _model):
            return _StubQuery()

    stub_db = _StubDB()
    gold = [
        json.loads(line)
        for line in GOLD_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    answerable = [r for r in gold if r["answerable"]]

    all_meta = faiss_service.get_all_chunks_metadata()
    doc_chunk_texts: Dict[str, List[str]] = collections.defaultdict(list)
    for m in all_meta:
        doc_chunk_texts[m["document_id"]].append(m["text"])
    total_rel = {
        row["id"]: sum(
            1
            for ct in doc_chunk_texts[row["document_id"]]
            if metrics.matched_span_indices(ct, [sp["text"] for sp in row["spans"]])
        )
        for row in answerable
    }

    def agg(recs):
        ks = ["recall@1", "recall@3", "recall@5", "recall@10", "precision@3", "precision@5", "mrr", "ndcg@10", "num_returned"]
        return {k: round(sum(r[k] for r in recs) / len(recs), 6) for k in ks}

    out = {}
    for cfg_name, fn in (
        (f"hybrid_no_rerank_k{val}", retrieval_service.search_chunks_fast),
        (f"hybrid_rerank_k{val}", retrieval_service.search_chunks),
    ):
        recs = []
        for row in answerable:
            with contextlib.redirect_stdout(io.StringIO()):
                chunks = fn(query=row["query"], db=stub_db, k=settings.TOP_K_RESULTS, document_id=row["document_id"])
            qm = metrics.evaluate_query_ranking(
                [c.get("text", "") for c in chunks],
                [sp["text"] for sp in row["spans"]],
                total_relevant_in_doc=total_rel[row["id"]],
            )
            recs.append({"document": row["document"], "num_returned": len(chunks), **qm})
        rbi = [r for r in recs if r["document"] == "rbi_annual_report"]
        small3 = [r for r in recs if r["document"] != "rbi_annual_report"]
        out[cfg_name] = {"overall": agg(recs), "rbi": agg(rbi), "small3": agg(small3)}

    return out


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        val = int(sys.argv[2])
        payload = _run_single_value(val)
        print("JSON_RESULT:" + json.dumps(payload))
        return

    sha = _sha256(GOLD_PATH)
    assert sha == EXPECTED_GOLD_SHA256, f"gold.jsonl hash mismatch: {sha}"

    fix_ref = json.loads((EVAL_DIR / "fix_results.json").read_text(encoding="utf-8"))["runs"]
    mismatches = []

    print("| Config | Scope | Metric | `fix_results` | Real Code | Delta | Match? |")
    print("|---|---|---|---:|---:|---:|---|")

    for val in (40, 200):
        env = dict(os.environ)
        env["FAISS_CANDIDATE_K"] = str(val)
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", str(val)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        json_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("JSON_RESULT:")][-1]
        actual = json.loads(json_line[len("JSON_RESULT:"):])

        for cfg_name in (f"hybrid_no_rerank_k{val}", f"hybrid_rerank_k{val}"):
            for scope in ("rbi", "overall", "small3"):
                for mk in ("recall@1", "recall@5", "recall@10", "precision@5", "mrr", "ndcg@10", "num_returned"):
                    ref_v = round(float(fix_ref[cfg_name][scope][mk]), 6)
                    act_v = round(float(actual[cfg_name][scope][mk]), 6)
                    delta = act_v - ref_v
                    ok = abs(delta) < 1e-5
                    if not ok:
                        mismatches.append((cfg_name, scope, mk, ref_v, act_v, delta))
                    if mk in ("recall@5", "mrr", "ndcg@10", "num_returned"):
                        print(f"| `{cfg_name}` | `{scope}` | `{mk}` | {ref_v:.3f} | {act_v:.3f} | {delta:+.4f} | {'YES' if ok else 'NO'} |")

    if mismatches:
        print("\nMISMATCHES FOUND:", mismatches)
        sys.exit(1)
    print("\nALL_EXACT_MATCH: Real unpatched code reproduces eval/fix_results.json for k=40 and k=200.")


if __name__ == "__main__":
    main()
