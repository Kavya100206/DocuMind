"""
Unit tests verifying integrity of eval/gold.jsonl against extracted source text.

Checks:
- Required schema fields present on every row, and NO chunk IDs are stored.
- Every answerable query has >= 1 span, and every span appears VERBATIM on
  the claimed page of its document in eval/corpus_pages.json.
- Every unanswerable query has spans == [].
- Query counts meet Stage 2 constraints (40-50 answerable, 10 unanswerable,
  <= 50% from RBI Annual Report).
- Document IDs match eval/corpus_manifest.json and exclude both resumes.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
GOLD_PATH = EVAL_DIR / "gold.jsonl"
PAGES_PATH = EVAL_DIR / "corpus_pages.json"
MANIFEST_PATH = EVAL_DIR / "corpus_manifest.json"

ALLOWED_TYPES = {"direct_lookup", "paraphrased", "multi_part", "numeric_exact", "unanswerable"}
FORBIDDEN_KEYS = {"chunk_id", "chunk_index", "chunk_ids"}


def _load_gold():
    rows = []
    with GOLD_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_pages():
    return json.loads(PAGES_PATH.read_text(encoding="utf-8"))


def _load_manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_gold_schema_and_no_chunk_ids():
    rows = _load_gold()
    ids = set()
    for row in rows:
        for k in ("id", "document_id", "document", "query_type", "answerable", "query", "spans"):
            assert k in row, f"Missing key {k} in row {row.get('id')}"
        assert row["id"] not in ids, f"Duplicate id {row['id']}"
        ids.add(row["id"])
        assert not (set(row.keys()) & FORBIDDEN_KEYS), f"Forbidden chunk ID key in {row['id']}"
        assert row["query_type"] in ALLOWED_TYPES, f"Bad query_type {row['query_type']} in {row['id']}"
        assert isinstance(row["query"], str) and row["query"].strip()
        if row["answerable"]:
            assert row["query_type"] != "unanswerable"
            assert len(row["spans"]) >= 1, f"Answerable row {row['id']} has no spans"
            for sp in row["spans"]:
                assert set(sp.keys()) == {"page", "text"}, f"Bad span keys in {row['id']}"
                assert not (set(sp.keys()) & FORBIDDEN_KEYS)
        else:
            assert row["query_type"] == "unanswerable"
            assert row["spans"] == [], f"Unanswerable row {row['id']} should have empty spans"


def test_gold_spans_appear_verbatim_in_source():
    rows = _load_gold()
    corpus = _load_pages()
    for row in rows:
        if not row["answerable"]:
            continue
        doc_id = row["document_id"]
        assert doc_id in corpus, f"Unknown document_id {doc_id} in {row['id']}"
        pages_by_num = {p["page_number"]: p["text"] for p in corpus[doc_id]["pages"]}
        for idx, sp in enumerate(row["spans"]):
            page_num = sp["page"]
            assert page_num in pages_by_num, f"Page {page_num} missing in {row['id']}"
            assert sp["text"] in pages_by_num[page_num], (
                f"Span {idx} in {row['id']} NOT verbatim on page {page_num} of {row['document']}: "
                f"{sp['text']!r}"
            )


def test_gold_counts_and_document_balance():
    rows = _load_gold()
    manifest = _load_manifest()
    valid_doc_ids = {d["doc_id"] for d in manifest["documents"]}
    assert len(valid_doc_ids) == 4
    for row in rows:
        assert row["document_id"] in valid_doc_ids
        assert "resume" not in row["document"].lower()

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    assert 40 <= len(answerable) <= 50, f"Expected 40-50 answerable, got {len(answerable)}"
    assert len(unanswerable) == 16, f"Expected 16 unanswerable (10 original + 6 near-miss), got {len(unanswerable)}"
    near_miss = [r for r in unanswerable if r.get("unanswerable_kind") == "near_miss"]
    assert len(near_miss) == 6, f"Expected 6 near-miss unanswerable, got {len(near_miss)}"

    rbi_total = sum(1 for r in rows if r["document"] == "rbi_annual_report")
    rbi_ans = sum(1 for r in answerable if r["document"] == "rbi_annual_report")
    assert rbi_total <= len(rows) / 2, f"RBI share {rbi_total}/{len(rows)} exceeds 50%"
    assert rbi_ans <= len(answerable) / 2, f"RBI answerable share {rbi_ans}/{len(answerable)} exceeds 50%"

    types = collections.Counter(r["query_type"] for r in answerable)
    for t in ("direct_lookup", "paraphrased", "multi_part", "numeric_exact"):
        assert types[t] >= 1, f"Missing query type {t}"
