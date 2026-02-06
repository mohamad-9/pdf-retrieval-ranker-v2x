# ==================
# FILE: src/eval_runner.py
# ==================

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from src.config import load_settings
from src.embedder import Embedder
from src.index_store import load_index
from src.ranker import rank_with_embeddings


def load_questions(path: str) -> List[Dict[str, str]]:
    """
    Supports:
    - list of objects: [{"id":"Q1","question":"..."}, ...]
    - list of strings: ["question 1", "question 2", ...]
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("questions.json must be a JSON list.")

    out: List[Dict[str, str]] = []
    for i, item in enumerate(data, start=1):
        if isinstance(item, str):
            out.append({"id": f"Q{i}", "question": item})
        elif isinstance(item, dict) and "question" in item:
            out.append({"id": item.get("id", f"Q{i}"), "question": item["question"]})
        else:
            raise ValueError("Each item must be a string or an object with a 'question' field.")
    return out


def run_eval(
    config_path: str,
    questions_path: str = "data/questions.json",
    out_path: str = "outputs/eval_results.json",
    top_k: int = 10,
) -> Dict[str, Any]:
    """
    Runs retrieval for all questions and writes results to eval_results.json.
    Includes FULL chunk text in the output JSON (not preview).
    """
    if top_k < 0:
        raise ValueError("top_k must be >= 0.")

    cfg = load_settings(config_path)
    chunks, chunk_emb = load_index()

    embedder = Embedder(
        model_name=cfg.embedding_model,
        device=cfg.device,
        batch_size=cfg.batch_size,
        normalize=cfg.normalize_embeddings,
    )

    questions = load_questions(questions_path)

    results: List[Dict[str, Any]] = []
    for q in questions:
        q_text = q["question"]
        q_emb = embedder.embed_query(q_text)

        ranked = rank_with_embeddings(
            question=q_text,
            chunks=chunks,
            chunk_embeddings=chunk_emb,
            query_embedding=q_emb,
            metric=cfg.metric,
            normalize_to_percent=cfg.normalize_to_percent,
            hybrid_enabled=cfg.hybrid_enabled,
            lexical_weight=cfg.lexical_weight,
            code_query_extra_weight=cfg.code_query_extra_weight,
        )

        top = ranked[:top_k] if top_k > 0 else ranked

        top_results: List[Dict[str, Any]] = []
        for idx, r in enumerate(top, start=1):
            top_results.append(
                {
                    "rank": idx,
                    "score_percent": float(r.score_percent),
                    "pdf_page": int(r.chunk.page_number),
                    "printed_page": int(r.chunk.printed_page),
                    "chunk_id": r.chunk.chunk_id,
                    "text": r.chunk.text,  # FULL TEXT
                }
            )

        results.append(
            {
                "id": q.get("id"),
                "question": q_text,
                "chunks_ranked_total": len(ranked),
                "top_k": top_k,
                "top_results": top_results,
            }
        )

    payload: Dict[str, Any] = {
        "config": asdict(cfg) if hasattr(cfg, "__dataclass_fields__") else cfg.__dict__,
        "results": results,
    }

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return payload
