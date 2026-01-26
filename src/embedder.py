# ======================
# FILE: src/embedder.py
# ======================

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


def l2_normalize(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / denom


@dataclass
class Embedder:
    model_name: str
    device: str = "cpu"
    batch_size: int = 32
    normalize: bool = True

    def _model(self) -> SentenceTransformer:
        return SentenceTransformer(self.model_name, device=self.device)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        model = self._model()
        emb = model.encode(texts, batch_size=self.batch_size, convert_to_numpy=True)
        emb = np.asarray(emb, dtype=np.float32)
        if self.normalize:
            emb = l2_normalize(emb)
        return emb

    def embed_query(self, question: str) -> np.ndarray:
        model = self._model()
        emb = model.encode([question], batch_size=1, convert_to_numpy=True)
        emb = np.asarray(emb, dtype=np.float32)
        if self.normalize:
            emb = l2_normalize(emb)
        return emb[0]
