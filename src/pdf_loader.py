# =========================
# FILE: src/pdf_loader.py
# =========================

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from pypdf import PdfReader


@dataclass
class PageText:
    """
    Represents extracted text from a single PDF page.

    page_number: PDF internal page number (1-based)
    printed_page: page_number + page_offset (can be negative in front-matter)
    """
    page_number: int
    printed_page: int
    text: str


def load_pdf_pages(
    pdf_path: str,
    page_offset: int = 0,
    max_pages: Optional[int] = None,
) -> List[PageText]:
    """
    Extract text from a PDF.

    Args:
        pdf_path: Path to the PDF file (e.g. data/latest.pdf)
        page_offset: Add this value to the PDF page number to produce printed_page.
                     Example: if printed numbers start at PDF page 5, then page_offset = -4.
        max_pages: If provided, only load first N pages (for debugging).
    """
    reader = PdfReader(pdf_path)

    pages: List[PageText] = []
    total_pages = len(reader.pages)

    limit = total_pages if max_pages is None else min(max_pages, total_pages)

    for i in range(limit):
        pdf_page_num = i + 1  # 1-based
        printed_page = pdf_page_num + int(page_offset)

        raw = reader.pages[i].extract_text() or ""
        text = raw.strip()

        if text:  # keep only non-empty pages
            pages.append(
                PageText(
                    page_number=pdf_page_num,
                    printed_page=printed_page,
                    text=text,
                )
            )

    return pages
