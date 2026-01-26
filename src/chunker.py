# =======================
# FILE: src/chunker.py
# =======================

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from src.pdf_loader import PageText


@dataclass
class Chunk:
    """
    Final chunk unit used by retrieval.

    page_number: internal PDF page index (1-based)
    printed_page: page_number + offset (may be negative for front matter/TOC)
    """
    chunk_id: str
    text: str
    page_number: int
    printed_page: int
    word_count: int


def _word_count(text: str) -> int:
    return len([w for w in text.split() if w.strip()])


def _split_into_sentences(text: str) -> List[str]:
    """
    Very simple sentence splitter (beginner-friendly).
    Not perfect, but good enough for our first semantic chunker.
    """
    text = text.replace("\n", " ").strip()
    if not text:
        return []
    # naive split on period + other endings
    parts = []
    buf = []
    for ch in text:
        buf.append(ch)
        if ch in ".!?":
            s = "".join(buf).strip()
            if s:
                parts.append(s)
            buf = []
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / denom


def semantic_chunk(
    pages: List[PageText],
    threshold: float,
    lookback_window: int,
    chunk_size_words: int,
    min_chunk_words: int,
    model_name: str = "all-MiniLM-L6-v2",
    device: str = "cpu",
) -> List[Chunk]:
    """
    Semantic chunking (simple + deterministic):

    1) Create small base units (sentences) in order
    2) Embed each sentence
    3) Walk through sentences and merge while similarity stays high
    4) Start new chunk when:
       - semantic similarity drops below threshold, OR
       - chunk size would exceed chunk_size_words
    5) Enforce min_chunk_words by merging small tail chunks backwards

    Returns a list of Chunk objects.
    """

    # 1) Build base units with page mapping
    units: List[Tuple[str, int, int]] = []  # (sentence, pdf_page, printed_page)
    for p in pages:
        sentences = _split_into_sentences(p.text)
        for s in sentences:
            if s.strip():
                units.append((s.strip(), p.page_number, p.printed_page))

    if not units:
        return []

    # 2) Embed base units (sentences)
    model = SentenceTransformer(model_name, device=device)
    unit_texts = [u[0] for u in units]
    emb = model.encode(unit_texts, batch_size=64, convert_to_numpy=True)
    emb = np.asarray(emb, dtype=np.float32)
    emb = _l2_normalize(emb)

    # Helper: context embedding = mean of last N embeddings (normalized)
    def context_vec(i: int) -> np.ndarray:
        start = max(0, i - lookback_window)
        v = emb[start:i].mean(axis=0, keepdims=True)
        v = _l2_normalize(v)
        return v[0]

    # 3) Walk and build chunks
    chunks_text: List[str] = []
    chunks_meta: List[Tuple[int, int]] = []  # (pdf_page, printed_page)

    current_sents: List[str] = [units[0][0]]
    current_pdf_page = units[0][1]
    current_printed_page = units[0][2]

    for i in range(1, len(units)):
        sent, pdf_page, printed_page = units[i]

        current_text = " ".join(current_sents)
        curr_wc = _word_count(current_text)
        next_wc = _word_count(sent)

        # If adding would exceed size, we cut
        if curr_wc + next_wc > chunk_size_words:
            chunks_text.append(current_text)
            chunks_meta.append((current_pdf_page, current_printed_page))
            current_sents = [sent]
            current_pdf_page = pdf_page
            current_printed_page = printed_page
            continue

        # Semantic continuity: compare sentence to context of previous sentences
        ctx = context_vec(i)
        sim = float(np.dot(ctx, emb[i]))  # cosine (normalized vectors)

        if sim < threshold:
            # new chunk boundary
            chunks_text.append(current_text)
            chunks_meta.append((current_pdf_page, current_printed_page))
            current_sents = [sent]
            current_pdf_page = pdf_page
            current_printed_page = printed_page
        else:
            current_sents.append(sent)

    # flush last
    last_text = " ".join(current_sents).strip()
    if last_text:
        chunks_text.append(last_text)
        chunks_meta.append((current_pdf_page, current_printed_page))

    # 4) Enforce min_chunk_words by merging small chunks backwards
    merged_text: List[str] = []
    merged_meta: List[Tuple[int, int]] = []

    for idx, text in enumerate(chunks_text):
        if not merged_text:
            merged_text.append(text)
            merged_meta.append(chunks_meta[idx])
            continue

        if _word_count(text) < min_chunk_words:
            # merge into previous
            merged_text[-1] = (merged_text[-1] + " " + text).strip()
            # keep previous meta (start page)
        else:
            merged_text.append(text)
            merged_meta.append(chunks_meta[idx])

    # 5) Build Chunk objects with IDs
    out: List[Chunk] = []
    for i, text in enumerate(merged_text, start=1):
        pdf_page, printed_page = merged_meta[i - 1]
        out.append(
            Chunk(
                chunk_id=f"chunk-{i:04d}",
                text=text.strip(),
                page_number=int(pdf_page),
                printed_page=int(printed_page),
                word_count=_word_count(text),
            )
        )

    return out
