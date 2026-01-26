"""
embedder.py
Wraps sentence-transformers model for embedding text lists.

Important rules:
- If normalize=True, embeddings are L2-normalized.
- When normalized: dot == cosine.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=4)
def _get_model(model_name: str, device: str = "cpu") -> SentenceTransformer:
    """
    Cache the model so we don't reload it repeatedly.
    """
    return SentenceTransformer(model_name, device=device)


def embed_texts(
    texts: List[str],
    model_name: str,
    normalize: bool = True,
    batch_size: int = 32,
    device: str = "cpu",
) -> np.ndarray:
    """
    Returns embeddings as a numpy array: shape (N, D)
    """
    model = _get_model(model_name, device=device)

    embs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=normalize,  # sentence-transformers can do L2 normalize internally
    )

    # Ensure dtype float32 (efficient)
    return np.asarray(embs, dtype=np.float32)
