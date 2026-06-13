from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from .chunker import chunk_pages
from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .faiss_store import FaissStore
from .pdf_loader import extract_pdf_pages


def build_index_from_pdfs(pdf_paths: List[Path]) -> Dict:
    all_chunks = []
    total_pages = 0

    for path in pdf_paths:
        pages = extract_pdf_pages(path)
        total_pages += len(pages)
        chunks = chunk_pages(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        all_chunks.extend(chunks)

    store = FaissStore()
    stats = store.build(all_chunks)
    stats["documents"] = len(pdf_paths)
    stats["pages"] = total_pages
    return stats
