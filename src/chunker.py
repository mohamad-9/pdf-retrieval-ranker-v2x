"""
chunker.py
Semantic chunking implementation.

Steps:
1) Convert each page text into small "base units" (sentences).
2) Embed each base unit.
3) Walk through units in order and merge into chunks while topic stays similar.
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

    # Split on common sentence endings.
    # We keep it simple: ".", "?", "!"
    sentences: List[str] = []
    buf = []
    for ch in cleaned:
        buf.append(ch)
        if ch in [".", "?", "!"]:
            s = "".join(buf).strip()
            if s:
                sentences.append(s)
            buf = []

    # leftover
    tail = "".join(buf).strip()
    if tail:
        sentences.append(tail)

    # remove very tiny fragments
    sentences = [s.strip() for s in sentences if len(s.strip()) > 0]
    return sentences


def build_base_units(pages: List[Tuple[int, str]], base_unit: str = "sentence") -> List[BaseUnit]:
    """
    pages: list of (page_number, page_text)

    base_unit currently supports:
    - "sentence" (default)
    """
    units: List[BaseUnit] = []

    for page_number, page_text in pages:
        if base_unit != "sentence":
            raise ValueError("Only base_unit='sentence' is supported in Step 3.")

        for s in _split_into_sentences(page_text):
            wc = len(s.split())
            # Skip extremely short noise
            if wc < 3:
                continue
            units.append(BaseUnit(page_number=page_number, text=s, word_count=wc))

    return units


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity assuming vectors are already L2-normalized."""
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
    - Enforce min_chunk_words by merging tiny chunks into the next chunk when possible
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

        # If page changes, we flush chunk to preserve page traceability (simpler for Phase 1)
        if u.page_number != current_page and current_texts:
            flush_chunk()
            current_page = u.page_number

        # If chunk too big, flush
        if current_wc >= chunk_size_words and current_texts:
            flush_chunk()

        # Compute context embedding from last lookback_window units (including current chunk tail)
        start = max(0, i - lookback_window)
        context_emb = unit_embs[start:i].mean(axis=0)
        # Since mean may break exact normalization, renormalize if requested
        if normalize_embeddings:
            norm = np.linalg.norm(context_emb)
            if norm > 0:
                context_emb = context_emb / norm

        sim = _cosine(context_emb, unit_embs[i])  # dot == cosine if normalized

        if sim < threshold and current_texts:
            flush_chunk()

        # add unit to current chunk
        if not current_texts:
            current_page = u.page_number
        current_texts.append(u.text)
        current_wc += u.word_count

    flush_chunk()

    # Post-process: merge chunks that are too small into the next chunk (simple pass)
    merged: List[Chunk] = []
    i = 0
    while i < len(chunks):
        c = chunks[i]
        if c.word_count < min_chunk_words and i + 1 < len(chunks):
            nxt = chunks[i + 1]
            combined_text = (c.text + " " + nxt.text).strip()
            combined_wc = c.word_count + nxt.word_count
            merged_chunk = Chunk(
                chunk_id=c.chunk_id,          # keep first id (simple)
                page_number=c.page_number,    # keep first page
                text=combined_text,
                word_count=combined_wc,
            )
            merged.append(merged_chunk)
            i += 2
        else:
            merged.append(c)
            i += 1

    return merged
