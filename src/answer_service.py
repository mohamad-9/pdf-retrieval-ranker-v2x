from __future__ import annotations

from typing import Any, Dict

from src.answer_builder import build_answer
from src.config import load_settings
from src.llm.llm_answer_builder import build_llm_answer
from src.retrieval_service import query_index


def answer_question(config_path: str, question: str, top_k: int = 5) -> Dict[str, Any]:
    """
    Shared deterministic /answer logic.
    Reused by FastAPI endpoint and offline scripts.
    """
    retrieval = query_index(
        config_path=config_path,
        question=question,
        top_k=top_k,
        show_full_first_n=0,
    )

    top_results = retrieval.get("top_results", [])
    built = build_answer(question, top_results, max_citations=2)

    return {
        "question": question,
        "answer": built["answer"],
        "citations": built["citations"],
        "confidence": built["confidence"],
        "top_k": top_k,
    }


def answer_llm_question(config_path: str, question: str, top_k: int = 5) -> Dict[str, Any]:
    """
    Shared /answer_llm logic.
    Retrieval is unchanged; only synthesis changes.
    """
    retrieval = query_index(
        config_path=config_path,
        question=question,
        top_k=top_k,
        show_full_first_n=0,
    )
    top_results = retrieval.get("top_results", [])
    cfg = load_settings(config_path)
    built = build_llm_answer(question=question, ranked_chunks=top_results, cfg=cfg)
    return {
        "question": question,
        "answer": built["answer"],
        "citations": built["citations"],
        "confidence": built["confidence"],
        "top_k": top_k,
        "llm": built["llm"],
        "llm_used": bool(built.get("llm_used", False)),
    }
