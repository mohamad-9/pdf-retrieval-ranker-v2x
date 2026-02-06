# =========================
# FILE: src/page_offset.py
# =========================

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Tuple, List

from pypdf import PdfReader

# Looks for a printed page number in lines near the bottom/top.
_ARABIC_PAGE_RE = re.compile(r"^\s*(\d{1,4})\s*$")


@dataclass(frozen=True)
class OffsetDetection:
    offset: int
    samples_used: int
    best_guess_count: int
    candidates: List[Tuple[int, int, int]]  # (pdf_page, printed_page, offset)


def _extract_printed_page_number(page_text: str) -> Optional[int]:
    """
    Heuristic:
    - Split into lines
    - Check last ~6 lines first (footer)
    - Also check first ~4 lines (header)
    Return an int printed page if found, else None.
    """
    if not page_text:
        return None

    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    if not lines:
        return None

    # footer first
    tail = lines[-6:] if len(lines) >= 6 else lines
    for ln in reversed(tail):
        m = _ARABIC_PAGE_RE.match(ln)
        if m:
            n = int(m.group(1))
            # sanity range (avoid picking years like 2018)
            if 1 <= n <= 500:
                return n

    # header fallback
    head = lines[:4]
    for ln in head:
        m = _ARABIC_PAGE_RE.match(ln)
        if m:
            n = int(m.group(1))
            if 1 <= n <= 500:
                return n

    return None


def detect_page_number_offset(pdf_path: str, max_pages: int = 25) -> Optional[OffsetDetection]:
    """
    Returns the most likely offset such that:
        printed_page = pdf_page + offset

    Uses a majority vote over pages where we can detect a printed page number.

    If not enough evidence exists, returns None.
    """
    reader = PdfReader(pdf_path)
    total = len(reader.pages)
    limit = min(max_pages, total)

    candidates: List[Tuple[int, int, int]] = []
    offsets: List[int] = []

    for i in range(limit):
        pdf_page_num = i + 1  # 1-based
        text = (reader.pages[i].extract_text() or "").strip()
        printed = _extract_printed_page_number(text)
        if printed is None:
            continue
        off = printed - pdf_page_num
        candidates.append((pdf_page_num, printed, off))
        offsets.append(off)

    if len(offsets) < 3:
        # not enough signal
        return None

    counts = Counter(offsets)
    best_offset, best_count = counts.most_common(1)[0]

    return OffsetDetection(
        offset=int(best_offset),
        samples_used=len(offsets),
        best_guess_count=int(best_count),
        candidates=candidates,
    )


def _cli() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Detect printed page offset from a PDF")
    ap.add_argument("--pdf", required=True, help="Path to PDF (e.g., data/latest.pdf)")
    ap.add_argument("--max-pages", type=int, default=25, help="Number of pages to sample")
    args = ap.parse_args()

    det = detect_page_number_offset(args.pdf, max_pages=args.max_pages)
    if not det:
        print("No reliable offset detected (fallback would be 0).")
        return

    print(f"Detected offset: {det.offset}")
    print(f"samples_used: {det.samples_used}, best_guess_count: {det.best_guess_count}")
    print("first candidates (pdf_page, printed_page, offset):")
    for tup in det.candidates[:10]:
        print(" ", tup)


if __name__ == "__main__":
    _cli()
