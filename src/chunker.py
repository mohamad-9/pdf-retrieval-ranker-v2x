"""
chunker.py
Semantic chunking implementation (Phase 1).

Key requirements:
- Build chunks by topic similarity (semantic threshold).
- Preserve page number (traceability).
- Enforce:
  - min_chunk_words (no tiny chunks)
  - chunk_size_words (avoid huge chunks)
- Chunk IDs must be sequential (no skipping).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from src.embedder import embed_texts


@dataclass(frozen=True)
class BaseUnit:
    page_number: int
    text: str
    word_count: int


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    page_number: int
    text: str
    word_count: int


def _split_into_sentences(text: str) -> List[str]:
    """
    Simple sentence splitter (no extra libs).
    Good enough for Phase 1.

    Later we can use spaCy for better sentence boundaries.
    """
    cleaned = " ".join(text.replace("\n", " ").split())

    sentences: List[str] = []
    buf: List[str] = []
    for ch in cleaned:
        buf.append(ch)
        if ch in [".", "?", "!"]:
            s = "".join(buf).strip()
            if s:
                sentences.append(s)
            buf = []

    tail = "".join(buf).strip()
    if tail:
        sentences.append(tail)

    return [s.strip() for s in sentences if s.strip()]


def build_base_units(pages: List[Tuple[int, str]], base_unit: str = "sentence") -> List[BaseUnit]:
    """
    Convert pages into base units.
    pages: list of (page_number, text)
    """
    if base_unit != "sentence":
        raise ValueError("Only base_unit='sentence' is supported in this phase.")

    units: List[BaseUnit] = []
    for page_number, page_text in pages:
        for s in _split_into_sentences(page_text):
            wc = len(s.split())
            if wc < 3:
                continue
            units.append(BaseUnit(page_number=page_number, text=s, word_count=wc))
    return units


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity if vectors are L2-normalized."""
    return float(np.dot(a, b))


def _merge_chunks(left: Chunk, right: Chunk) -> Chunk:
    """Merge right into left (keep left page_number)."""
    return Chunk(
        chunk_id=left.chunk_id,
        page_number=left.page_number,
        text=(left.text + " " + right.text).strip(),
        word_count=left.word_count + right.word_count,
    )


def _enforce_min_without_breaking_max(
    chunks: List[Chunk],
    min_chunk_words: int,
    chunk_size_words: int,
) -> List[Chunk]:
    """
    Fix tiny chunks while trying NOT to exceed chunk_size_words.

    Strategy for a tiny chunk at index i:
    - Try merge into previous if prev_wc + cur_wc <= chunk_size_words
    - Else try merge into next if cur_wc + next_wc <= chunk_size_words (merge cur into next)
    - Else merge into the neighbor that results in the smaller combined chunk
      (still might exceed, but avoids runaway giant chunks).
    """
    if not chunks:
        return []

    # Work on a mutable list
    out = chunks[:]

    i = 0
    while i < len(out):
        c = out[i]

        if c.word_count >= min_chunk_words:
            i += 1
            continue

        prev_exists = i - 1 >= 0
        next_exists = i + 1 < len(out)

        # If it's the only chunk, nothing we can do
        if not prev_exists and not next_exists:
            break

        # Prefer merge into previous if it fits max
        if prev_exists:
            prev = out[i - 1]
            if prev.word_count + c.word_count <= chunk_size_words:
                out[i - 1] = _merge_chunks(prev, c)
                out.pop(i)
                # Step back to re-check previous in case it became tiny (unlikely)
                i = max(0, i - 1)
                continue

        # Else try merge into next if it fits max (merge current into next by making next the "left")
        if next_exists:
            nxt = out[i + 1]
            if c.word_count + nxt.word_count <= chunk_size_words:
                out[i + 1] = _merge_chunks(c, nxt)  # keep current page_number
                out.pop(i)
                # Keep i the same to re-check the new chunk at i (which was next)
                continue

        # If neither merge fits max, choose the smaller combined neighbor to avoid runaway giant chunks
        if prev_exists and next_exists:
            prev = out[i - 1]
            nxt = out[i + 1]
            combine_prev = prev.word_count + c.word_count
            combine_next = c.word_count + nxt.word_count

            if combine_prev <= combine_next:
                out[i - 1] = _merge_chunks(prev, c)
                out.pop(i)
                i = max(0, i - 1)
            else:
                out[i + 1] = _merge_chunks(c, nxt)
                out.pop(i)
            continue

        # If only previous exists (last chunk)
        if prev_exists and not next_exists:
            prev = out[i - 1]
            out[i - 1] = _merge_chunks(prev, c)
            out.pop(i)
            i = max(0, i - 1)
            continue

        # If only next exists (first chunk)
        if next_exists and not prev_exists:
            nxt = out[i + 1]
            out[i + 1] = _merge_chunks(c, nxt)
            out.pop(i)
            continue

        i += 1

    return out


def semantic_chunk(
    base_units: List[BaseUnit],
    model_name: str,
    threshold: float,
    chunk_size_words: int,
    min_chunk_words: int,
    lookback_window: int = 3,
    normalize_embeddings: bool = True,
) -> List[Chunk]:
    """
    Create semantic chunks by merging base units while topic remains similar.

    - We flush on page boundary (simple traceability for Phase 1).
    - We flush when similarity drops below threshold.
    - We flush when chunk reaches chunk_size_words.
    - Then we post-process tiny chunks safely.
    - Then we renumber chunk IDs.
    """
    if not base_units:
        return []

    unit_texts = [u.text for u in base_units]
    unit_embs = embed_texts(unit_texts, model_name=model_name, normalize=normalize_embeddings)

    chunks: List[Chunk] = []
    current_texts: List[str] = []
    current_wc = 0
    current_page = base_units[0].page_number
    chunk_index = 0

    def flush_chunk() -> None:
        nonlocal chunk_index, current_texts, current_wc, current_page
        if not current_texts:
            return
        chunk_index += 1
        chunks.append(
            Chunk(
                chunk_id=f"chunk-{chunk_index:04d}",
                page_number=current_page,
                text=" ".join(current_texts).strip(),
                word_count=current_wc,
            )
        )
        current_texts = []
        current_wc = 0

    # start
    current_texts.append(base_units[0].text)
    current_wc += base_units[0].word_count

    for i in range(1, len(base_units)):
        u = base_units[i]

        # page boundary flush (Phase 1)
        if u.page_number != current_page and current_texts:
            flush_chunk()
            current_page = u.page_number

        # size cap flush
        if current_wc >= chunk_size_words and current_texts:
            flush_chunk()

        # context embedding (lookback)
        start = max(0, i - lookback_window)
        context_emb = unit_embs[start:i].mean(axis=0)

        if normalize_embeddings:
            norm = np.linalg.norm(context_emb)
            if norm > 0:
                context_emb = context_emb / norm

        sim = _cosine(context_emb, unit_embs[i])

        if sim < threshold and current_texts:
            flush_chunk()

        if not current_texts:
            current_page = u.page_number

        current_texts.append(u.text)
        current_wc += u.word_count

    flush_chunk()

    # Enforce min without creating huge chunks
    fixed = _enforce_min_without_breaking_max(
        chunks=chunks,
        min_chunk_words=min_chunk_words,
        chunk_size_words=chunk_size_words,
    )

    # Renumber IDs sequentially (no gaps)
    renumbered: List[Chunk] = []
    for idx, c in enumerate(fixed, start=1):
        renumbered.append(
            Chunk(
                chunk_id=f"chunk-{idx:04d}",
                page_number=c.page_number,
                text=c.text,
                word_count=c.word_count,
            )
        )

    return renumbered
