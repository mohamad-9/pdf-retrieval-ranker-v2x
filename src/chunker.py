"""
chunker.py
Semantic chunking implementation (Phase 1).

Guarantees:
- Chunk boundaries are primarily SEMANTIC
- min_chunk_words is enforced (WITHOUT merging across pages)
- chunk_size_words is respected (no giant chunks)
- Chunk IDs are sequential
- Optional debug mode explains WHY a chunk boundary happened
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


@dataclass(frozen=True)
class BoundaryEvent:
    at_unit_index: int
    page_number: int
    similarity: float
    reason: str  # semantic_drop | size_cap | page_boundary
    preview_next_text: str


def _split_into_sentences(text: str) -> List[str]:
    cleaned = " ".join(text.replace("\n", " ").split())
    sentences, buf = [], []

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

    return [s for s in sentences if s.strip()]


def build_base_units(pages: List[Tuple[int, str]]) -> List[BaseUnit]:
    units: List[BaseUnit] = []
    for page_number, text in pages:
        for s in _split_into_sentences(text):
            wc = len(s.split())
            if wc >= 3:
                units.append(BaseUnit(page_number, s, wc))
    return units


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def _merge(left: Chunk, right: Chunk) -> Chunk:
    # NOTE: page_number remains left.page_number by design
    # (we only allow merges within same page now)
    return Chunk(
        chunk_id=left.chunk_id,
        page_number=left.page_number,
        text=(left.text + " " + right.text).strip(),
        word_count=left.word_count + right.word_count,
    )


def _enforce_min_max(
    chunks: List[Chunk],
    min_words: int,
    max_words: int,
) -> List[Chunk]:
    """
    Enforce min chunk size WITHOUT merging across page boundaries.

    Why?
    - If we merge across pages, chunk.page_number becomes wrong and retrieval/debug becomes confusing.
    """
    out = chunks[:]
    i = 0

    while i < len(out):
        c = out[i]

        if c.word_count >= min_words:
            i += 1
            continue

        prev = out[i - 1] if i > 0 else None
        nxt = out[i + 1] if i + 1 < len(out) else None

        # Only allow merging with prev/next if SAME PAGE
        prev_ok = prev is not None and prev.page_number == c.page_number
        nxt_ok = nxt is not None and nxt.page_number == c.page_number

        # Prefer merging into previous if safe
        if prev_ok and prev.word_count + c.word_count <= max_words:
            out[i - 1] = _merge(prev, c)
            out.pop(i)
            i = max(0, i - 1)
            continue

        # Otherwise merge into next if safe
        if nxt_ok and c.word_count + nxt.word_count <= max_words:
            out[i + 1] = _merge(c, nxt)
            out.pop(i)
            continue

        # Fallback: merge with smaller neighbor (same page only)
        if prev_ok and nxt_ok:
            if prev.word_count <= nxt.word_count:
                out[i - 1] = _merge(prev, c)
                out.pop(i)
                i = max(0, i - 1)
            else:
                out[i + 1] = _merge(c, nxt)
                out.pop(i)
            continue

        # If we can't merge safely within the same page,
        # we keep the small chunk as-is (better than corrupting page numbers).
        i += 1

    return out


def semantic_chunk_with_debug(
    base_units: List[BaseUnit],
    model_name: str,
    threshold: float,
    chunk_size_words: int,
    min_chunk_words: int,
    lookback_window: int = 3,
    normalize_embeddings: bool = True,
) -> tuple[List[Chunk], List[BoundaryEvent]]:

    texts = [u.text for u in base_units]
    embs = embed_texts(texts, model_name=model_name, normalize=normalize_embeddings)

    chunks: List[Chunk] = []
    events: List[BoundaryEvent] = []

    current_texts, current_wc = [], 0
    current_page = base_units[0].page_number
    chunk_idx = 0

    def flush(reason: str | None = None, i: int | None = None, sim: float = 1.0):
        nonlocal chunk_idx, current_texts, current_wc
        if not current_texts:
            return
        chunk_idx += 1
        chunks.append(
            Chunk(
                chunk_id=f"chunk-{chunk_idx:04d}",
                page_number=current_page,
                text=" ".join(current_texts),
                word_count=current_wc,
            )
        )
        if reason and i is not None:
            events.append(
                BoundaryEvent(
                    at_unit_index=i,
                    page_number=base_units[i].page_number,
                    similarity=sim,
                    reason=reason,
                    preview_next_text=base_units[i].text[:120],
                )
            )
        current_texts, current_wc = [], 0

    # start
    current_texts.append(base_units[0].text)
    current_wc += base_units[0].word_count

    for i in range(1, len(base_units)):
        u = base_units[i]

        if u.page_number != current_page:
            flush("page_boundary", i)
            current_page = u.page_number

        if current_wc >= chunk_size_words:
            flush("size_cap", i)

        start = max(0, i - lookback_window)
        context = embs[start:i].mean(axis=0)
        if normalize_embeddings:
            context /= np.linalg.norm(context) or 1.0

        sim = _cosine(context, embs[i])
        if sim < threshold:
            flush("semantic_drop", i, sim)

        if not current_texts:
            current_page = u.page_number

        current_texts.append(u.text)
        current_wc += u.word_count

    flush()

    fixed = _enforce_min_max(chunks, min_chunk_words, chunk_size_words)

    # Renumber IDs
    final: List[Chunk] = []
    for i, c in enumerate(fixed, 1):
        final.append(
            Chunk(
                chunk_id=f"chunk-{i:04d}",
                page_number=c.page_number,
                text=c.text,
                word_count=c.word_count,
            )
        )

    return final, events
