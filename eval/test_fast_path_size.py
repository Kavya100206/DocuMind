"""
Verify retrieval_service.search_chunks_fast() caps returned chunks at k.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent


def _call_fast(doc_short_name: str, query: str) -> int:
    manifest = json.loads((EVAL_DIR / "corpus_manifest.json").read_text(encoding="utf-8"))
    doc = next(d for d in manifest["documents"] if d["short_name"] == doc_short_name)
    target_id = doc["doc_id"]
    target_name = doc["filename"]
    eval_index = str(EVAL_DIR / "index" / "faiss_index")

    code = f"""
import torch
torch.set_num_threads(1)
import faiss
faiss.omp_set_num_threads(1)
from types import SimpleNamespace
from app.config.settings import settings
settings.VECTOR_STORE_PATH = {eval_index!r}
assert settings.FAISS_CANDIDATE_K == 200, settings.FAISS_CANDIDATE_K
from app.services import retrieval_service

class _Q:
    def filter(self, _e): return self
    def first(self): return SimpleNamespace(id={target_id!r}, filename={target_name!r})
class _DB:
    def query(self, _m): return _Q()

results = retrieval_service.search_chunks_fast(
    query={query!r},
    db=_DB(),
    k=settings.TOP_K_RESULTS,
    document_id={target_id!r},
)
print('COUNT:' + str(len(results)))
"""
    env = dict(os.environ)
    env["DATABASE_URL"] = "sqlite:///:memory:"
    env["GROQ_API_KEY"] = ""
    env["DEBUG"] = "False"
    env.pop("FAISS_CANDIDATE_K", None)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    count_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("COUNT:")][-1]
    return int(count_line.split(":", 1)[1])


def test_fast_path_caps_rbi_at_top_k_results():
    n = _call_fast("rbi_annual_report", "What was the combined gross market borrowing in 2024-25?")
    assert 0 < n <= 20, f"Expected 1..20 chunks for RBI, got {n}"


def test_fast_path_caps_batch28_at_top_k_results():
    n = _call_fast("batch28_curriculum", "How many credits are required in total and for electives?")
    assert 0 < n <= 20, f"Expected 1..20 chunks for batch28_curriculum, got {n}"
