"""
Build a fresh, isolated FAISS index under eval/index/ for DocuMind retrieval eval.

Safety guarantees:
- Never touches data/faiss_index.index or data/faiss_index.meta.
- Never connects to Postgres or Groq (sets DATABASE_URL to in-memory SQLite and
  clears GROQ_API_KEY in-process before importing app modules).
- Never prints or logs API keys, env var values, or .env contents.
- Uses Python pathlib/glob exclusively so filenames containing apostrophes are safe.
- Reuses DocuMind's existing pdf_service, chunking_service, embedding_service,
  and faiss_service directly.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

# Force safe offline env overrides BEFORE importing any app.* module.
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["GROQ_API_KEY"] = ""
os.environ["DEBUG"] = "False"

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from langdetect import detect, DetectorFactory  # noqa: E402

DetectorFactory.seed = 0

from app.config.settings import settings  # noqa: E402
from app.services.pdf_service import extract_text_from_pdf  # noqa: E402
from app.services.chunking_service import chunk_by_sections  # noqa: E402

# Override vector store path to stay strictly inside eval/index/.
EVAL_INDEX_DIR = EVAL_DIR / "index"
EVAL_VECTOR_STORE_PATH = EVAL_INDEX_DIR / "faiss_index"
DATA_DIR = REPO_ROOT / "data"

assert EVAL_VECTOR_STORE_PATH.resolve().parent != DATA_DIR.resolve(), (
    "Refusing to point VECTOR_STORE_PATH at data/"
)
settings.VECTOR_STORE_PATH = str(EVAL_VECTOR_STORE_PATH)

# Approved 4-document corpus (resumes explicitly excluded).
# Match keys are substrings of the filenames inside uploads/.
APPROVED_DOCS = [
    ("rbi_annual_report", "ANNUALREPORT202425"),
    ("batch28_curriculum", "Curriculum"),
    ("orbitmind_proposal", "OrbitMind"),
    ("anomaly2_b", "Anomaly2_B"),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _select_unique_approved_pdfs() -> List[Dict[str, str]]:
    uploads_dir = REPO_ROOT / "uploads"
    all_pdfs = sorted(uploads_dir.glob("*.pdf"))
    selected = []
    for short_name, marker in APPROVED_DOCS:
        matches = [
            p for p in all_pdfs
            if marker in p.name and "resume" not in p.name.lower()
        ]
        if not matches:
            raise FileNotFoundError(f"Could not find PDF matching marker '{marker}' in {uploads_dir}")
        chosen = matches[0]
        # Filename format is "<uuid>_<original_filename>".
        doc_id = chosen.name.split("_", 1)[0]
        selected.append({
            "short_name": short_name,
            "doc_id": doc_id,
            "filename": chosen.name,
            "path": str(chosen),
            "sha256": _sha256_file(chosen),
        })
    return selected


def _detect_doc_language(pages: List[Dict]) -> Dict[str, object]:
    combined = "\n".join(p["text"] for p in pages if not p.get("is_empty") and p.get("text"))
    devanagari = sum(1 for ch in combined if "\u0900" <= ch <= "\u097f")
    sample = combined[:5000].strip()
    lang = "unknown"
    if sample:
        try:
            lang = detect(sample)
        except Exception:
            lang = "unknown"
    return {
        "language": lang,
        "devanagari_chars": devanagari,
        "total_chars": len(combined),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inventory-only",
        action="store_true",
        help="Extract pages, run chunk_by_sections, write manifest/pages JSON, skip embedding/FAISS.",
    )
    args = parser.parse_args()

    docs = _select_unique_approved_pdfs()
    print(f"Selected {len(docs)} approved PDFs (resumes excluded).")

    corpus_pages = {}
    manifest_docs = []
    all_chunks = []

    for doc in docs:
        pdf_path = Path(doc["path"])
        print(f"\n=== Extracting {doc['short_name']} ({doc['filename']}) ===")
        pages = extract_text_from_pdf(str(pdf_path))
        lang_info = _detect_doc_language(pages)
        chunks = chunk_by_sections(pages)
        for ch in chunks:
            ch["document_id"] = doc["doc_id"]
            ch["document_name"] = doc["filename"]
        all_chunks.extend(chunks)

        non_empty_pages = sum(1 for p in pages if not p.get("is_empty"))
        corpus_pages[doc["doc_id"]] = {
            "short_name": doc["short_name"],
            "doc_id": doc["doc_id"],
            "filename": doc["filename"],
            "pages": [
                {
                    "page_number": p["page_number"],
                    "text": p["text"],
                    "is_empty": bool(p.get("is_empty", False)),
                }
                for p in pages
            ],
        }
        manifest_docs.append({
            "short_name": doc["short_name"],
            "doc_id": doc["doc_id"],
            "filename": doc["filename"],
            "pdf_sha256": doc["sha256"],
            "total_pages": len(pages),
            "non_empty_pages": non_empty_pages,
            "chunk_count": len(chunks),
            "language": lang_info["language"],
            "devanagari_chars": lang_info["devanagari_chars"],
            "total_chars": lang_info["total_chars"],
            "avg_chunk_chars": round(sum(c.get("char_count", len(c["text"])) for c in chunks) / max(len(chunks), 1), 1),
        })
        print(
            f"Summary {doc['short_name']}: pages={len(pages)} (non_empty={non_empty_pages}), "
            f"chunks={len(chunks)}, lang={lang_info['language']}, devanagari={lang_info['devanagari_chars']}"
        )

    pages_out = EVAL_DIR / "corpus_pages.json"
    pages_out.write_text(json.dumps(corpus_pages, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote extracted pages to {pages_out}")

    manifest = {
        "index_path": str(EVAL_VECTOR_STORE_PATH),
        "chunking": {
            "function": "app.services.chunking_service.chunk_by_sections",
            "CHUNK_SIZE": settings.CHUNK_SIZE,
            "CHUNK_OVERLAP": settings.CHUNK_OVERLAP,
        },
        "embedding_model": settings.LOCAL_EMBEDDING_MODEL,
        "embedding_dimension": settings.EMBEDDING_DIMENSION,
        "documents": manifest_docs,
        "totals": {
            "documents": len(manifest_docs),
            "total_pages": sum(d["total_pages"] for d in manifest_docs),
            "non_empty_pages": sum(d["non_empty_pages"] for d in manifest_docs),
            "total_chunks": len(all_chunks),
        },
    }
    manifest_out = EVAL_DIR / "corpus_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote manifest to {manifest_out}")

    if args.inventory_only:
        print("\nInventory-only mode: skipped embedding and FAISS index build.")
        return

    import torch
    torch.set_num_threads(1)
    from app.services.embedding_service import embed_chunks
    from app.services import faiss_service
    import faiss
    faiss.omp_set_num_threads(1)

    # Clean any prior eval index so rebuilds never append duplicates.
    EVAL_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    for ext in (".index", ".meta"):
        p = Path(str(EVAL_VECTOR_STORE_PATH) + ext)
        if p.exists():
            p.unlink()

    print(f"\nEmbedding {len(all_chunks)} chunks with {settings.LOCAL_EMBEDDING_MODEL}...")
    embedded = embed_chunks(all_chunks)
    faiss_service.build_and_save_index(embedded)

    # Record eval index hashes too.
    eval_hashes = {}
    for ext in (".index", ".meta"):
        p = Path(str(EVAL_VECTOR_STORE_PATH) + ext)
        eval_hashes[str(p.relative_to(REPO_ROOT))] = _sha256_file(p)
    manifest["eval_index_hashes"] = eval_hashes
    manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nFresh eval index built successfully inside eval/index/!")
    print(json.dumps(manifest["totals"], indent=2))


if __name__ == "__main__":
    main()
