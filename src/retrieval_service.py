from __future__ import annotations

import os
from typing import Any, Dict, List

from src.chunker import semantic_chunk
from src.config import load_settings
from src.embedder import Embedder
from src.index_store import INDEX_CHUNKS_JSON, INDEX_EMB_NPY, load_index, save_index
from src.pdf_loader import load_pdf_pages
from src.page_offset import detect_page_number_offset
from src.ranker import rank_with_embeddings


def build_index(config_path: str) -> Dict[str, Any]:
    cfg = load_settings(config_path)

    if cfg.page_number_offset is not None:
        offset = cfg.page_number_offset
        det = None
    else:
        det = detect_page_number_offset(cfg.pdf_path, max_pages=25)
        offset = det.offset if det is not None else 0

    if os.getenv("OFFSET_DEBUG") == "1":
        print(f"[offset] using offset={offset} (configured={cfg.page_number_offset})")
        if det:
            print(f"[offset] samples={det.samples_used} best_count={det.best_guess_count}")
            preview = det.candidates[:5]
            print(f"[offset] candidates (pdf, printed, offset) -> {preview}")

    pages = load_pdf_pages(cfg.pdf_path, page_offset=offset)

    chunks = semantic_chunk(
        pages=pages,
        threshold=cfg.threshold,
        lookback_window=cfg.lookback_window,
        chunk_size_words=cfg.chunk_size_words,
        min_chunk_words=cfg.min_chunk_words,
    )

    embedder = Embedder(
        model_name=cfg.embedding_model,
        device=cfg.device,
        batch_size=cfg.batch_size,
        normalize=cfg.normalize_embeddings,
    )
    embeddings = embedder.embed_texts([chunk.text for chunk in chunks])
    save_index(chunks=chunks, embeddings=embeddings)

    return {
        "chunks": len(chunks),
        "embeddings_shape": list(embeddings.shape),
        "index_chunks_path": str(INDEX_CHUNKS_JSON),
        "index_embeddings_path": str(INDEX_EMB_NPY),
    }


def query_index(
    config_path: str,
    question: str,
    top_k: int,
    show_full_first_n: int = 0,
) -> Dict[str, Any]:
    if not question or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if top_k < 0:
        raise ValueError("top_k must be >= 0.")
    if show_full_first_n < 0:
        raise ValueError("show_full_first_n must be >= 0.")

    cfg = load_settings(config_path)
    chunks, chunk_emb = load_index()

    embedder = Embedder(
        model_name=cfg.embedding_model,
        device=cfg.device,
        batch_size=cfg.batch_size,
        normalize=cfg.normalize_embeddings,
    )
    q_emb = embedder.embed_query(question)

    ranked = rank_with_embeddings(
        question=question,
        chunks=chunks,
        chunk_embeddings=chunk_emb,
        query_embedding=q_emb,
        metric=cfg.metric,
        normalize_to_percent=cfg.normalize_to_percent,
        hybrid_enabled=cfg.hybrid_enabled,
        lexical_weight=cfg.lexical_weight,
        code_query_extra_weight=cfg.code_query_extra_weight,
    )

    top = ranked if top_k == 0 else ranked[:top_k]
    top_results: List[Dict[str, Any]] = []
    for idx, result in enumerate(top, start=1):
        top_results.append(
            {
                "rank": idx,
                "score_percent": float(result.score_percent),
                "pdf_page": int(result.chunk.page_number),
                "printed_page": int(result.chunk.printed_page),
                "chunk_id": result.chunk.chunk_id,
                "text": result.chunk.text,
            }
        )

    return {
        "question": question,
        "chunks_ranked_total": len(ranked),
        "top_k": top_k,
        "top_results": top_results,
    }
