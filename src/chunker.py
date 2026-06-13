from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict
from typing import Dict, List
from .pdf_loader import PageText


@dataclass
class Chunk:
    chunk_id: str
    source: str
    page_start: int
    page_end: int
    text: str

    def to_dict(self) -> Dict:
        return asdict(self)


def _stable_chunk_id(source: str, page_start: int, page_end: int, text: str) -> str:
    raw = f"{source}|{page_start}|{page_end}|{text[:300]}".encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()[:16]


def chunk_pages(pages: List[PageText], chunk_size: int = 1200, overlap: int = 200) -> List[Chunk]:
    """Create overlapping chunks while preserving page metadata."""
    chunks: List[Chunk] = []

    for page in pages:
        text = page.text
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if len(chunk_text) > 80:
                chunk_id = _stable_chunk_id(page.source, page.page_number, page.page_number, chunk_text)
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        source=page.source,
                        page_start=page.page_number,
                        page_end=page.page_number,
                        text=chunk_text,
                    )
                )

            if end >= len(text):
                break
            start = max(end - overlap, start + 1)

    # De-duplicate by chunk_id
    seen = set()
    unique_chunks: List[Chunk] = []
    for chunk in chunks:
        if chunk.chunk_id not in seen:
            seen.add(chunk.chunk_id)
            unique_chunks.append(chunk)

    return unique_chunks
