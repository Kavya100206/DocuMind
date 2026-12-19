"""
Tests for Settings.FAISS_CANDIDATE_K and document_id scoping in retrieval_service.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent


def _run_py(code: str, extra_env: dict | None = None) -> str:
    env = dict(os.environ)
    env["DATABASE_URL"] = "sqlite:///:memory:"
    env["GROQ_API_KEY"] = ""
    env["DEBUG"] = "False"
    env.pop("FAISS_CANDIDATE_K", None)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_faiss_candidate_k_defaults_to_200():
    out = _run_py(
        "from app.config.settings import settings; "
        "assert hasattr(settings, 'FAISS_CANDIDATE_K'); "
        "print(settings.FAISS_CANDIDATE_K)"
    )
    assert out == "200"


def test_env_var_40_restores_old_candidate_count_in_both_functions():
    code = """
import os
from unittest.mock import patch
from app.config.settings import settings
assert settings.FAISS_CANDIDATE_K == 40, settings.FAISS_CANDIDATE_K
from app.services import retrieval_service, faiss_service

seen_ks = []
def fake_search(query_text, k=5):
    seen_ks.append(k)
    return []

with patch.object(faiss_service, 'search', side_effect=fake_search):
    retrieval_service.search_chunks(query='test query', db=None, k=20, document_id='doc-1')
    retrieval_service.search_chunks_fast(query='test query', db=None, k=20, document_id='doc-1')
    # Also verify k > FAISS_CANDIDATE_K respects max(k, FAISS_CANDIDATE_K)
    retrieval_service.search_chunks_fast(query='test query', db=None, k=50, document_id='doc-1')

print(','.join(str(x) for x in seen_ks))
"""
    out = _run_py(code, extra_env={"FAISS_CANDIDATE_K": "40"})
    assert out == "40,40,50"


def test_search_chunks_scopes_results_to_single_document_id():
    manifest = json.loads((EVAL_DIR / "corpus_manifest.json").read_text(encoding="utf-8"))
    orb = next(d for d in manifest["documents"] if d["short_name"] == "orbitmind_proposal")
    target_id = orb["doc_id"]
    target_name = orb["filename"]
    eval_index = str(EVAL_DIR / "index" / "faiss_index")

    code = f"""
import torch
torch.set_num_threads(1)
import faiss
faiss.omp_set_num_threads(1)
from types import SimpleNamespace
from app.config.settings import settings
settings.VECTOR_STORE_PATH = {eval_index!r}
from app.services import retrieval_service

class _Q:
    def filter(self, _e): return self
    def first(self): return SimpleNamespace(id={target_id!r}, filename={target_name!r})
class _DB:
    def query(self, _m): return _Q()

results = retrieval_service.search_chunks(
    query='What are the limitations of the satellite tasking proposal?',
    db=_DB(),
    k=20,
    document_id={target_id!r},
)
assert len(results) > 0, 'expected non-empty results'
assert all(r['document_id'] == {target_id!r} for r in results), 'cross-document leak!'
print('OK', len(results))
"""
    out = _run_py(code)
    assert out.splitlines()[-1].startswith("OK ")
