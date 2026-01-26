"""
ranker.py
Compute similarity between a question and ALL chunks, then sort.

Rules:
- Always rank ALL chunks.
- top_k affects display only.
- Embeddings MUST be L2-normalized.
- Similarity metric:
  - cosine (default)
  - dot allowed only if normalized (then dot == cosine)
- Output score normalized to percent (0..100).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal

import numpy as np

from src.chunker import Chunk
from src.embedder import embed_texts


SimilarityMetric = Literal["cosine", "dot"]


@dataclass(frozen=True)
class RankedChunk:
    chunk: Chunk
    score: float  # 0.0 .. 1.0
    score_percent: float  # 0.0 .. 100.0


def _normalize_percent(scores_0_1: np.ndarray) -> np.ndarray:
    """
    Map scores to 0..100 using min-max normalization over this query result set.

    Why min-max?
    - User asked: 100% = best match, 0% = worst match (per query).
    - This matches your "re-ordered doc" idea.

    Note: If all scores equal, we return all 100.
    """
    s_min = float(scores_0_1.min())
    s_max = float(scores_0_1.max())
    if s_max - s_min < 1e-12:
        return np.full_like(scores_0_1, 100.0, dtype=np.float32)
    return ((scores_0_1 - s_min) / (s_max - s_min) * 100.0).astype(np.float32)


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
    Rank ALL chunks for a question and return sorted list (best -> worst).
    """
    if not chunks:
        return []

    if metric not in ("cosine", "dot"):
        raise ValueError("metric must be 'cosine' or 'dot'")

    # Enforce normalization rule
    if metric == "dot" and not normalize_embeddings:
        raise ValueError("dot metric is only allowed when embeddings are normalized (dot == cosine).")

    # Embed question (shape: (1, D))
    q_emb = embed_texts(
        [question],
        model_name=model_name,
        normalize=normalize_embeddings,
        batch_size=batch_size,
        device=device,
    )[0]  # (D,)

    # Embed all chunks (shape: (N, D))
    chunk_texts = [c.text for c in chunks]
    c_embs = embed_texts(
        chunk_texts,
        model_name=model_name,
        normalize=normalize_embeddings,
        batch_size=batch_size,
        device=device,
    )  # (N, D)

    # Similarity for each chunk (N,)
    # If normalized: dot == cosine
    scores = np.dot(c_embs, q_emb)  # (N,)

    # Convert to percent
    if normalize_to_percent:
        perc = _normalize_percent(scores)
    else:
        perc = (scores * 100.0).astype(np.float32)

    ranked: List[RankedChunk] = []
    for c, s, p in zip(chunks, scores.tolist(), perc.tolist()):
        ranked.append(RankedChunk(chunk=c, score=float(s), score_percent=float(p)))

    ranked.sort(key=lambda rc: rc.score, reverse=True)
    return ranked
