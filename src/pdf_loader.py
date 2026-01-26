"""
pdf_loader.py
Loads a PDF from disk and extracts text page-by-page.

Why page-by-page?
- Later, each chunk must keep its source page number for traceability.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from pypdf import PdfReader


@dataclass(frozen=True)
class PageText:
    """One PDF page worth of extracted text."""
    page_number: int  # 1-based (humans count from 1)
    text: str


def load_pdf_pages(pdf_path: str) -> List[PageText]:
    """
    Extract text from every page in the PDF.

    Notes:
    - Some PDF pages may return None/empty text (scanned PDFs, images, etc.)
    - We normalize by stripping whitespace.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found at path: {pdf_path}")

    reader = PdfReader(str(path))

    pages: List[PageText] = []
    for idx, page in enumerate(reader.pages):
        raw = page.extract_text() or ""
        cleaned = raw.strip()

        # Keep page even if empty? For retrieval we usually skip empties.
        # Here: we skip truly empty pages to reduce noise.
        if cleaned:
            pages.append(PageText(page_number=idx + 1, text=cleaned))

    return pages
