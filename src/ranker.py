# =========================
# FILE: src/ranker.py
# =========================

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Literal

import numpy as np

from src.chunker import Chunk

Metric = Literal["cosine", "dot"]


@dataclass
class RankedChunk:
    chunk: Chunk
    score: float
    score_percent: float


_CODE_PATTERN = re.compile(r"[\(\)\[\]\{\},]|::|==|!=|<=|>=|->|:=|\d")
_WORD_PATTERN = re.compile(r"[A-Za-z0-9_]+")


def _looks_like_code(q: str) -> bool:
    return bool(_CODE_PATTERN.search(q))


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _WORD_PATTERN.findall(text)]


def _lexical_overlap_score(query: str, doc: str) -> float:
    q_tokens = set(_tokenize(query))
    if not q_tokens:
        return 0.0
    d_tokens = set(_tokenize(doc))
    return len(q_tokens & d_tokens) / max(1, len(q_tokens))


def _minmax_to_percent(scores: np.ndarray) -> np.ndarray:
    s_min = float(scores.min())
    s_max = float(scores.max())
    if abs(s_max - s_min) < 1e-12:
        return np.full_like(scores, 100.0, dtype=np.float32)
    return ((scores - s_min) / (s_max - s_min) * 100.0).astype(np.float32)


def rank_with_embeddings(
    question: str,
    chunks: List[Chunk],
    chunk_embeddings: np.ndarray,  # (N, D)
    query_embedding: np.ndarray,   # (D,)
    metric: Metric = "cosine",
    normalize_to_percent: bool = True,
    # Hybrid knobs
    hybrid_enabled: bool = False,
    lexical_weight: float = 0.12,
    code_query_extra_weight: float = 0.10,
) -> List[RankedChunk]:
    """
    Rank using precomputed embeddings.

    IMPORTANT:
    - If embeddings are L2-normalized, dot == cosine.
    - We assume embeddings are already normalized if your config says so.
    """
    if not chunks:
        return []

    if chunk_embeddings.shape[0] != len(chunks):
        raise ValueError("chunk_embeddings rows must match number of chunks")

    if metric not in ("cosine", "dot"):
        raise ValueError(f"Unsupported metric: {metric}")

    # semantic similarity
    sem = np.dot(chunk_embeddings, query_embedding).astype(np.float32)

    # optional hybrid lexical boost
    if hybrid_enabled:
        w = float(lexical_weight)
        if _looks_like_code(question):
            w = min(0.35, w + float(code_query_extra_weight))
        lex = np.array([_lexical_overlap_score(question, c.text) for c in chunks], dtype=np.float32)
        scores = (1.0 - w) * sem + w * lex
    else:
        scores = sem

    if normalize_to_percent:
        perc = _minmax_to_percent(scores)
    else:
        perc = (scores * 100.0).astype(np.float32)

    ranked = [
        RankedChunk(chunk=chunks[i], score=float(scores[i]), score_percent=float(perc[i]))
        for i in range(len(chunks))
    ]
    ranked.sort(key=lambda r: r.score, reverse=True)
    return ranked
