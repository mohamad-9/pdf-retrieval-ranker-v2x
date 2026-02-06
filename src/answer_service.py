from __future__ import annotations

from typing import Any, Dict

from src.answer_builder import build_answer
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
