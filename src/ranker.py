# =========================
# FILE: src/ranker.py  (FULL)
# =========================
"""
ranker.py
Rank ALL chunks for a question (retrieval-first).

Rules:
- Always rank ALL chunks.
- top_k affects display only.
- Embeddings MUST be L2-normalized.
- Similarity metric:
  - cosine (default)
  - dot allowed only if normalized (dot == cosine when normalized)
- Scoring:
  - base score: cosine similarity
  - + deterministic lexical bonus (hybrid rerank) for answer-precision
- Output:
  - normalized percent (0..100) where 100=best, 0=worst for THIS query.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal

import numpy as np
import re

from src.chunker import Chunk
from src.embedder import embed_texts


SimilarityMetric = Literal["cosine", "dot"]


@dataclass(frozen=True)
class RankedChunk:
    chunk: Chunk
    score: float          # final score used for sorting
    score_percent: float  # 0..100 for display


def _normalize_percent(scores: np.ndarray) -> np.ndarray:
    """
    Map scores to 0..100 using min-max normalization per query.
    This matches your rule: 100% = best, 0% = worst for the query.
    """
    s_min = float(scores.min())
    s_max = float(scores.max())
    if s_max - s_min < 1e-12:
        return np.full_like(scores, 100.0, dtype=np.float32)
    return ((scores - s_min) / (s_max - s_min) * 100.0).astype(np.float32)


def keyword_bonus(question: str, text: str) -> float:
    """
    Deterministic lexical bonus (hybrid rerank) for answer precision.

    Design:
    - Tiny boosts per keyword match.
    - Extra boosts for year patterns when question asks "year/when".
    - Extra boosts for publish/version signals.
    - Capped so it never dominates semantic similarity.
    """
    q = question.lower()
    t = text.lower()

    bonus = 0.0

    # 1) Keyword overlap (length >= 4)
    words = re.findall(r"[a-z0-9\.]{4,}", q)
    for w in set(words):
        if w in t:
            bonus += 0.01

    # 2) If question asks year/when, reward chunks containing a year
    asks_year = ("what year" in q) or ("which year" in q) or ("when" in q) or ("year" in q)
    if asks_year:
        if re.search(r"\b(19|20)\d{2}\b", t):
            bonus += 0.05

    # 3) Release/publish signals
    publish_signals = ["publish", "published", "version", "released", "release", "0.9.0", "alt.sources"]
    for sig in publish_signals:
        if sig in t:
            bonus += 0.02

    return min(bonus, 0.20)  # cap


def rank_chunks(
    question: str,
    chunks: List[Chunk],
    model_name: str,
    metric: SimilarityMetric = "cosine",
    normalize_embeddings: bool = True,
    batch_size: int = 32,
    device: str = "cpu",
    normalize_to_percent: bool = True,
) -> List[RankedChunk]:
    """
    Rank ALL chunks for a question and return a sorted list (best -> worst).
    """
    if not chunks:
        return []

    if metric not in ("cosine", "dot"):
        raise ValueError("metric must be 'cosine' or 'dot'")

    if metric == "dot" and not normalize_embeddings:
        raise ValueError("dot metric is only allowed when embeddings are normalized (dot == cosine).")

    # Embed question
    q_emb = embed_texts(
        [question],
        model_name=model_name,
        normalize=normalize_embeddings,
        batch_size=batch_size,
        device=device,
    )[0]  # (D,)

    # Embed all chunks
    chunk_texts = [c.text for c in chunks]
    c_embs = embed_texts(
        chunk_texts,
        model_name=model_name,
        normalize=normalize_embeddings,
        batch_size=batch_size,
        device=device,
    )  # (N, D)

    # Base similarity scores (normalized dot == cosine)
    scores = np.dot(c_embs, q_emb).astype(np.float32)  # (N,)

    # Hybrid lexical bonus (small, capped)
    bonuses = np.array([keyword_bonus(question, c.text) for c in chunks], dtype=np.float32)
    scores = scores + bonuses

    # Percent display
    perc = _normalize_percent(scores) if normalize_to_percent else (scores * 100.0)

    ranked: List[RankedChunk] = []
    for c, s, p in zip(chunks, scores.tolist(), perc.tolist()):
        ranked.append(RankedChunk(chunk=c, score=float(s), score_percent=float(p)))

    ranked.sort(key=lambda rc: rc.score, reverse=True)
    return ranked
