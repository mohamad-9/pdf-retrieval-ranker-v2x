"""
chunker.py
Semantic chunking implementation.

Steps:
1) Convert each page text into small "base units" (sentences).
2) Embed each base unit.
3) Walk through units in order and merge into chunks while topic stays similar.
4) Enforce min_chunk_words in a robust way (no tiny chunks in final output).
5) Renumber chunk IDs sequentially after merging (no skipping IDs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from src.embedder import embed_texts


@dataclass(frozen=True)
class BaseUnit:
    """Smallest unit used for semantic chunking (usually a sentence)."""
    page_number: int
    text: str
    word_count: int


@dataclass(frozen=True)
class Chunk:
    """Final chunk produced by semantic chunking."""
    chunk_id: str
    page_number: int
    text: str
    word_count: int


def _split_into_sentences(text: str) -> List[str]:
    """
    Simple sentence splitter (beginner-friendly, no extra libs).
    Not perfect, but good enough for Phase 1.

    Later we can replace this with spaCy or nltk for better splitting.
    """
    # Normalize whitespace
    cleaned = " ".join(text.replace("\n", " ").split())

    # Split on common sentence endings: ".", "?", "!"
    sentences: List[str] = []
    buf: List[str] = []
    for ch in cleaned:
        buf.append(ch)
        if ch in [".", "?", "!"]:
            s = "".join(buf).strip()
            if s:
                sentences.append(s)
            buf = []

    # leftover text (no final punctuation)
    tail = "".join(buf).strip()
    if tail:
        sentences.append(tail)

    return [s.strip() for s in sentences if s.strip()]


def build_base_units(pages: List[Tuple[int, str]], base_unit: str = "sentence") -> List[BaseUnit]:
    """
    Convert pages into base units.

    pages: list of (page_number, page_text)
    base_unit: currently supports only "sentence" in this project phase.
    """
    units: List[BaseUnit] = []

    if base_unit != "sentence":
        raise ValueError("Only base_unit='sentence' is supported in Step 3.")

    for page_number, page_text in pages:
        for s in _split_into_sentences(page_text):
            wc = len(s.split())
            # Skip extremely short noise
            if wc < 3:
                continue
            units.append(BaseUnit(page_number=page_number, text=s, word_count=wc))

    return units


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity assuming vectors are already L2-normalized.
    If vectors are normalized: dot(a, b) == cosine(a, b).
    """
    return float(np.dot(a, b))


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

    Rules:
    - Compare current unit to recent context embedding (lookback_window)
    - If similarity < threshold => start new chunk
    - If chunk word_count >= chunk_size_words => start new chunk
    - Enforce min_chunk_words via post-processing merges
    - Renumber IDs after final merge
    """
    if not base_units:
        return []

    # Embed all base units in one go (batching handled in embedder.py)
    unit_texts = [u.text for u in base_units]
    unit_embs = embed_texts(unit_texts, model_name=model_name, normalize=normalize_embeddings)

    chunks: List[Chunk] = []
    current_texts: List[str] = []
    current_wc = 0
    current_page = base_units[0].page_number
    chunk_index = 0

    def flush_chunk() -> None:
        """Push current chunk to output list and reset working buffers."""
        nonlocal chunk_index, current_texts, current_wc, current_page
        if not current_texts:
            return
        chunk_index += 1
        chunk_id = f"chunk-{chunk_index:04d}"
        text = " ".join(current_texts).strip()
        chunks.append(Chunk(chunk_id=chunk_id, page_number=current_page, text=text, word_count=current_wc))
        current_texts = []
        current_wc = 0

    # Start with first unit
    current_texts.append(base_units[0].text)
    current_wc += base_units[0].word_count
    current_page = base_units[0].page_number

    for i in range(1, len(base_units)):
        u = base_units[i]

        # If page changes, flush chunk to preserve page traceability (simple & safe for Phase 1)
        if u.page_number != current_page and current_texts:
            flush_chunk()
            current_page = u.page_number

        # If chunk too big, flush
        if current_wc >= chunk_size_words and current_texts:
            flush_chunk()

        # Compute context embedding from last lookback_window units
        start = max(0, i - lookback_window)
        context_emb = unit_embs[start:i].mean(axis=0)

        # Mean breaks exact normalization, so re-normalize the context vector if needed
        if normalize_embeddings:
            norm = np.linalg.norm(context_emb)
            if norm > 0:
                context_emb = context_emb / norm

        sim = _cosine(context_emb, unit_embs[i])

        # If topic changed, start new chunk
        if sim < threshold and current_texts:
            flush_chunk()

        # Add unit to current chunk
        if not current_texts:
            current_page = u.page_number
        current_texts.append(u.text)
        current_wc += u.word_count

    # Flush last chunk
    flush_chunk()

    # ----------------------------
    # Post-process (IMPORTANT):
    # Enforce min_chunk_words robustly by merging small chunks.
    # Strategy:
    # - If a chunk is too small, merge it into the previous chunk if possible.
    # - Otherwise merge into the next chunk (rare, only if it's the first).
    # ----------------------------
    merged: List[Chunk] = []

    for c in chunks:
        if not merged:
            merged.append(c)
            continue

        if c.word_count < min_chunk_words:
            prev = merged[-1]
            merged[-1] = Chunk(
                chunk_id=prev.chunk_id,
                page_number=prev.page_number,
                text=(prev.text + " " + c.text).strip(),
                word_count=prev.word_count + c.word_count,
            )
        else:
            merged.append(c)

    # Edge case: if the last chunk is still too small, merge into previous
    if len(merged) >= 2 and merged[-1].word_count < min_chunk_words:
        last = merged.pop()
        prev = merged[-1]
        merged[-1] = Chunk(
            chunk_id=prev.chunk_id,
            page_number=prev.page_number,
            text=(prev.text + " " + last.text).strip(),
            word_count=prev.word_count + last.word_count,
        )

    # Re-number chunk IDs sequentially after merging so IDs never skip.
    renumbered: List[Chunk] = []
    for idx, c in enumerate(merged, start=1):
        renumbered.append(
            Chunk(
                chunk_id=f"chunk-{idx:04d}",
                page_number=c.page_number,
                text=c.text,
                word_count=c.word_count,
            )
        )

    return renumbered
