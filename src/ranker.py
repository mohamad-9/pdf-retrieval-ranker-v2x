# =========================
# FILE: src/ranker.py
# =========================

from __future__ import annotations

import math
import os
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
_DOT_LEADER_PATTERN = re.compile(r"\.{4,}")
_SECTION_PATTERN = re.compile(r"\b\d+(?:\.\d+){1,}\b")
_PUNCT_PATTERN = re.compile(r"[^\w\s]")
_NAME_PATTERN = re.compile(r"\b[A-Z][a-z]+ (?:(?:van|von|de) )?[A-Z][a-z]+\b")
_YEAR_PATTERN = re.compile(r"\b(18|19|20)\d{2}\b")
_PUBLISH_PATTERN = re.compile(r"\b(publish|published|release|released|posted)\b", re.IGNORECASE)
_TOC_KEYWORD_PATTERN = re.compile(
    r"\b(contents?|chapter|release|documentation|table of contents|basic python)\b",
    re.IGNORECASE,
)
_NAME_BANNED_WORDS = {"documentation", "release", "chapter", "contents", "python"}


def _looks_like_code(q: str) -> bool:
    return bool(_CODE_PATTERN.search(q))


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _WORD_PATTERN.findall(text)]


def _has_person_like_name(text: str) -> bool:
    """
    Detect simple person-like names while filtering out common document words.
    Prevents false positives like 'Basic Python Documentation'.
    """
    for match in _NAME_PATTERN.finditer(text):
        words = match.group(0).lower().split()
        if any(w in _NAME_BANNED_WORDS for w in words):
            continue
        return True
    return False


def _idf_weighted_overlap_score(
    query_tokens: set[str],
    doc_tokens: set[str],
    idf: dict[str, float],
    query_idf_sum: float,
) -> float:
    if not query_tokens or query_idf_sum <= 0.0:
        return 0.0
    overlap = query_tokens & doc_tokens
    if not overlap:
        return 0.0
    score = sum(idf[t] for t in overlap) / query_idf_sum
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return float(score)


def _toc_penalty(text: str) -> float:
    """
    Mild penalty for TOC/junk-formatted chunks so they don't dominate
    lexical-heavy scoring. Returns multiplier in [0.7, 1.0].
    """
    if not text:
        return 1.0

    dot_leader = bool(_DOT_LEADER_PATTERN.search(text))
    section_hits = len(_SECTION_PATTERN.findall(text))
    letters = len(re.findall(r"[A-Za-z]", text))
    punct = len(_PUNCT_PATTERN.findall(text))
    punct_ratio = punct / max(1, letters)
    digits = len(re.findall(r"\d", text))
    digit_ratio = digits / max(1, len(text))
    keyword_hit = bool(_TOC_KEYWORD_PATTERN.search(text))
    # rough measure of outline-style short lines
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    short_lines = sum(1 for ln in lines if len(ln) <= 40)
    short_line_ratio = short_lines / max(1, len(lines)) if lines else 0.0

    signals = 0
    if dot_leader:
        signals += 1
    if section_hits >= 3:
        signals += 1
    if punct_ratio > 0.30:  # unusually punctuation-dense
        signals += 1
    if digit_ratio > 0.12:
        signals += 1
    if keyword_hit:
        signals += 1
    if short_line_ratio > 0.35:
        signals += 1

    if signals == 0:
        penalty = 1.0
    elif signals == 1:
        penalty = 0.92
    elif signals == 2:
        penalty = 0.88
    else:
        penalty = 0.83

    return max(0.7, min(1.0, penalty))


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

    # optional hybrid lexical boost (IDF-weighted to reduce common-word bias)
    if hybrid_enabled:
        w = float(lexical_weight)
        if _looks_like_code(question):
            w = min(0.35, w + float(code_query_extra_weight))

        doc_tokens_list: List[set[str]] = []
        df: dict[str, int] = {}
        for chunk in chunks:
            tokens = set(_tokenize(chunk.text))
            doc_tokens_list.append(tokens)
            for t in tokens:
                df[t] = df.get(t, 0) + 1

        query_tokens = set(_tokenize(question))
        if not query_tokens:
            lex = np.zeros(len(chunks), dtype=np.float32)
        else:
            n_docs = len(chunks)
            idf = {t: math.log((n_docs + 1) / (df.get(t, 0) + 1)) + 1.0 for t in query_tokens}
            query_idf_sum = sum(idf.values())
            lex = np.array(
                [
                    _idf_weighted_overlap_score(query_tokens, doc_tokens_list[i], idf, query_idf_sum)
                    for i in range(len(chunks))
                ],
                dtype=np.float32,
            )
        scores = (1.0 - w) * sem + w * lex
    else:
        lex = np.zeros_like(sem, dtype=np.float32)
        scores = sem

    # Mild TOC/junk penalty reduces dot-leader dominance after combining signals.
    penalties = np.array([_toc_penalty(c.text) for c in chunks], dtype=np.float32)
    scores = scores * penalties

    # Answerability boost: prefer chunks that look like they contain names + year + publish verb
    q_lower = question.lower()
    is_factoid = any(
        key in q_lower
        for key in (
            "who",
            "published",
            "first version",
            "in what year",
            "when",
        )
    )
    boosts: List[float] = []
    if is_factoid:
        for c in chunks:
            has_year = bool(_YEAR_PATTERN.search(c.text))
            has_name = _has_person_like_name(c.text)
            has_publish = bool(_PUBLISH_PATTERN.search(c.text))

            if has_year and has_publish and has_name:
                boosts.append(1.15)
            elif has_year and has_publish:
                boosts.append(1.10)
            elif has_year and has_name:
                boosts.append(1.06)
            else:
                boosts.append(1.0)
    else:
        boosts = [1.0] * len(chunks)

    if boosts:
        scores = scores * np.asarray(boosts, dtype=np.float32)

    # Front-matter prior: gently demote cover/TOC pages while keeping determinism.
    front_pen = []
    for c in chunks:
        if c.printed_page < 0:
            front_pen.append(0.80)
        elif c.printed_page < 1 or c.page_number <= 2:
            front_pen.append(0.88)
        else:
            front_pen.append(1.0)
    if front_pen:
        front_penalties = np.asarray(front_pen, dtype=np.float32)
        scores = scores * front_penalties
    else:
        front_penalties = np.ones(len(chunks), dtype=np.float32)

    if normalize_to_percent:
        perc = _minmax_to_percent(scores)
    else:
        perc = (scores * 100.0).astype(np.float32)

    ranked = [
        RankedChunk(chunk=chunks[i], score=float(scores[i]), score_percent=float(perc[i]))
        for i in range(len(chunks))
    ]
    ranked.sort(key=lambda r: r.score, reverse=True)

    if os.getenv("RANK_DEBUG") == "1":
        top_n = min(10, len(ranked))
        print("DEBUG top scores (chunk_id, sem, lex, toc_pen, boost, front_pen, score):")
        for i in range(top_n):
            idx = chunks.index(ranked[i].chunk)
            print(
                ranked[i].chunk.chunk_id,
                f"sem={sem[idx]:.4f}",
                f"lex={lex[idx]:.4f}",
                f"pen={penalties[idx]:.2f}",
                f"boost={boosts[idx]:.2f}",
                f"front={front_penalties[idx]:.2f}",
                f"score={scores[idx]:.4f}",
            )

    if os.getenv("RANK_DEBUG_OFFSET") == "1":
        _debug_print_page_one_locator(chunks)
    return ranked


def _debug_print_page_one_locator(chunks: List[Chunk]) -> None:
    """
    Helper: find candidate chunk for printed page 1 after 'Must Have Python Basics'.
    Prints pdf_page, printed_page (with current offset), and a short snippet.
    """
    target = "must have python basics"
    best_chunk: Chunk | None = None
    best_score = -1
    for c in chunks:
        text_lower = c.text.lower()
        if target not in text_lower:
            continue
        lines = [ln.strip() for ln in c.text.splitlines() if ln.strip()]
        has_line_one = any(ln == "1" for ln in lines)
        score = 1 + int(has_line_one)
        if score > best_score:
            best_score = score
            best_chunk = c

    if best_chunk:
        snippet = best_chunk.text[:120].replace("\n", " ")
        print(
            "DEBUG page_offset probe:",
            f"pdf_page={best_chunk.page_number}",
            f"printed_page={best_chunk.printed_page}",
            f"snippet='{snippet}...'",
        )
