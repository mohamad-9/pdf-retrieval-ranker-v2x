from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np

from src.chunker import Chunk


OUTPUTS_DIR = Path("outputs")
INDEX_CHUNKS_JSON = OUTPUTS_DIR / "index_chunks.json"
INDEX_EMB_NPY = OUTPUTS_DIR / "index_embeddings.npy"
INDEX_MISSING_ERROR = "Index not found. Run --build-index first."


def ensure_outputs_dir() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def chunk_to_dict(chunk: Chunk) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "pdf_page": chunk.page_number,
        "printed_page": chunk.printed_page,
        "text": chunk.text,
        "word_count": chunk.word_count,
    }


def chunk_from_dict(raw: dict) -> Chunk:
    return Chunk(
        chunk_id=raw["chunk_id"],
        text=raw["text"],
        page_number=int(raw["pdf_page"]),
        printed_page=int(raw["printed_page"]),
        word_count=int(raw["word_count"]),
    )


def save_index(chunks: List[Chunk], embeddings: np.ndarray) -> None:
    ensure_outputs_dir()
    INDEX_CHUNKS_JSON.write_text(
        json.dumps([chunk_to_dict(chunk) for chunk in chunks], indent=2),
        encoding="utf-8",
    )
    np.save(INDEX_EMB_NPY, np.asarray(embeddings, dtype=np.float32))


def load_index() -> Tuple[List[Chunk], np.ndarray]:
    if not INDEX_CHUNKS_JSON.exists() or not INDEX_EMB_NPY.exists():
        raise FileNotFoundError(INDEX_MISSING_ERROR)

    chunks_raw = json.loads(INDEX_CHUNKS_JSON.read_text(encoding="utf-8"))
    chunks = [chunk_from_dict(raw) for raw in chunks_raw]
    emb = np.load(INDEX_EMB_NPY).astype(np.float32)
    return chunks, emb
