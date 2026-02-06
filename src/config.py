# ====================
# FILE: src/config.py
# ====================

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class Settings:
    # data
    pdf_path: str = "data/latest.pdf"
    page_number_offset: Optional[int] = None

    # embeddings
    embedding_model: str = "all-MiniLM-L6-v2"
    normalize_embeddings: bool = True
    batch_size: int = 32
    device: str = "cpu"

    # retrieval
    metric: str = "cosine"
    normalize_to_percent: bool = True

    # hybrid
    hybrid_enabled: bool = False
    lexical_weight: float = 0.12
    code_query_extra_weight: float = 0.10

    # chunking
    threshold: float = 0.72
    chunk_size_words: int = 300
    min_chunk_words: int = 40
    lookback_window: int = 3

    # llm (optional)
    llm_enabled: bool = False
    llm_provider: str = "ollama"
    llm_base_url: str = "http://127.0.0.1:11434"
    llm_model: str = "llama3.2:3b"
    llm_timeout_s: int = 60
    llm_max_context_chars: int = 12000
    llm_temperature: float = 0.0


def load_settings(config_path: str = "configs/config.yaml") -> Settings:
    path = Path(config_path)
    if not path.exists():
        return Settings()

    raw: Dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    data = raw.get("data", {}) or {}
    emb = raw.get("embeddings", {}) or {}
    chunk = raw.get("chunking", {}) or {}
    ret = raw.get("retrieval", {}) or {}
    llm = raw.get("llm", {}) or {}

    return Settings(
        pdf_path=data.get("pdf_path", "data/latest.pdf"),
        page_number_offset=(
            None if data.get("page_number_offset", None) is None else int(data.get("page_number_offset"))
        ),

        embedding_model=emb.get("model_name", "all-MiniLM-L6-v2"),
        normalize_embeddings=bool(emb.get("normalize_embeddings", True)),
        batch_size=int(emb.get("batch_size", 32)),
        device=str(emb.get("device", "cpu")),

        threshold=float(chunk.get("semantic_threshold", chunk.get("threshold", 0.72))),
        chunk_size_words=int(chunk.get("chunk_size_words", 300)),
        min_chunk_words=int(chunk.get("min_chunk_words", 40)),
        lookback_window=int(chunk.get("lookback_window", 3)),

        metric=str(ret.get("similarity_metric", ret.get("metric", "cosine"))),
        normalize_to_percent=bool(ret.get("normalize_to_percent", True)),

        hybrid_enabled=bool(ret.get("hybrid_enabled", False)),
        lexical_weight=float(ret.get("lexical_weight", 0.12)),
        code_query_extra_weight=float(ret.get("code_query_extra_weight", 0.10)),

        llm_enabled=bool(llm.get("enabled", False)),
        llm_provider=str(llm.get("provider", "ollama")),
        llm_base_url=str(llm.get("base_url", "http://127.0.0.1:11434")),
        llm_model=str(llm.get("model", "llama3.2:3b")),
        llm_timeout_s=int(llm.get("timeout_s", 60)),
        llm_max_context_chars=int(llm.get("max_context_chars", 12000)),
        llm_temperature=float(llm.get("temperature", 0.0)),
    )
