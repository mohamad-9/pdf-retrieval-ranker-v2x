# ==================
# FILE: src/main.py
# ==================

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from src.config import load_settings
from src.pdf_loader import load_pdf_pages
from src.chunker import semantic_chunk, Chunk
from src.embedder import Embedder
from src.ranker import rank_with_embeddings


OUTPUTS_DIR = Path("outputs")
INDEX_CHUNKS_JSON = OUTPUTS_DIR / "index_chunks.json"
INDEX_EMB_NPY = OUTPUTS_DIR / "index_embeddings.npy"


def _ensure_outputs_dir() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def _chunk_to_dict(c: Chunk) -> dict:
    return {
        "chunk_id": c.chunk_id,
        "pdf_page": c.page_number,      # pdf internal
        "printed_page": c.printed_page, # pdf_page + offset (can be negative in front matter)
        "text": c.text,
        "word_count": c.word_count,
    }


def _load_index() -> tuple[List[Chunk], np.ndarray]:
    if not INDEX_CHUNKS_JSON.exists() or not INDEX_EMB_NPY.exists():
        raise FileNotFoundError("Index not found. Run: python -m src.main --build-index")

    chunks_raw = json.loads(INDEX_CHUNKS_JSON.read_text(encoding="utf-8"))
    chunks: List[Chunk] = []
    for r in chunks_raw:
        chunks.append(
            Chunk(
                chunk_id=r["chunk_id"],
                text=r["text"],
                page_number=int(r["pdf_page"]),
                printed_page=int(r["printed_page"]),
                word_count=int(r["word_count"]),
            )
        )

    emb = np.load(INDEX_EMB_NPY)
    emb = np.asarray(emb, dtype=np.float32)
    return chunks, emb


def build_index(config_path: str) -> None:
    cfg = load_settings(config_path)
    _ensure_outputs_dir()

    pages = load_pdf_pages(cfg.pdf_path, page_offset=cfg.page_number_offset)

    # semantic chunking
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

    texts = [c.text for c in chunks]
    chunk_emb = embedder.embed_texts(texts)

    # Save
    INDEX_CHUNKS_JSON.write_text(json.dumps([_chunk_to_dict(c) for c in chunks], indent=2), encoding="utf-8")
    np.save(INDEX_EMB_NPY, chunk_emb)

    print("✅ Index built successfully")
    print(f"- chunks: {len(chunks)} -> {INDEX_CHUNKS_JSON}")
    print(f"- embeddings: {chunk_emb.shape} -> {INDEX_EMB_NPY}")


def answer_question(config_path: str, question: str, top_k: int, show_full: int) -> None:
    cfg = load_settings(config_path)

    chunks, chunk_emb = _load_index()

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
        metric=cfg.metric,  # cosine or dot
        normalize_to_percent=cfg.normalize_to_percent,
        hybrid_enabled=cfg.hybrid_enabled,
        lexical_weight=cfg.lexical_weight,
        code_query_extra_weight=cfg.code_query_extra_weight,
    )

    print(f"\nQuestion: {question}")
    print(f"Chunks ranked: {len(ranked)}\n")

    if top_k == 0:
        to_show = ranked
    else:
        to_show = ranked[:top_k]

    for i, r in enumerate(to_show, start=1):
        preview = r.chunk.text[:240].replace("\n", " ")
        print(f"{i}) {r.score_percent:.0f}% — (pdf_page {r.chunk.page_number}, printed_page {r.chunk.printed_page}) [{r.chunk.chunk_id}]")
        print(preview + ("..." if len(r.chunk.text) > 240 else ""))
        print()

        if show_full > 0 and i <= show_full:
            print("--- FULL CHUNK TEXT ---")
            print(r.chunk.text)
            print("--- END FULL TEXT ---\n")


def main() -> None:
    p = argparse.ArgumentParser(description="pdf-retrieval-ranker-v2x (retrieval-first)")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--build-index", action="store_true")
    p.add_argument("--question", type=str, default=None)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--show-full", type=int, default=0)

    args = p.parse_args()

    if args.build_index:
        build_index(args.config)
        return

    if args.question:
        answer_question(args.config, args.question, args.top_k, args.show_full)
        return

    print("Nothing to do. Try:\n  python -m src.main --build-index\n  python -m src.main --question \"...\" --top-k 10\n")


if __name__ == "__main__":
    main()

