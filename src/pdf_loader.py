from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List
from pypdf import PdfReader


@dataclass
class PageText:
    source: str
    page_number: int
    text: str


def extract_pdf_pages(path: Path) -> List[PageText]:
    """Extract selectable text from a PDF, page by page."""
    reader = PdfReader(str(path))
    pages: List[PageText] = []

    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = " ".join(text.split())
        if text.strip():
            pages.append(PageText(source=path.name, page_number=idx, text=text))

    if not pages:
        raise ValueError(
            f"No extractable text found in {path.name}. "
            "This PDF may be scanned/image-based. Try a text-based PDF first."
        )

    return pages
