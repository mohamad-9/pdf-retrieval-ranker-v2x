from unittest.mock import patch

from src.config import Settings
from src.llm.llm_answer_builder import build_llm_answer


def test_llm_factoid_guard_falls_back_for_heading_like_answer():
    cfg = Settings(
        llm_enabled=True,
        llm_provider="ollama",
        llm_base_url="http://127.0.0.1:11434",
        llm_model="llama3.2:3b",
        llm_timeout_s=5,
        llm_max_context_chars=2000,
        llm_temperature=0.0,
    )
    ranked_chunks = [
        {
            "chunk_id": "chunk-0017",
            "pdf_page": 7,
            "printed_page": 5,
            "score_percent": 100.0,
            "text": "Guido Van Rossum published the first version of Python in February 1991.",
        },
        {
            "chunk_id": "chunk-0001",
            "pdf_page": 1,
            "printed_page": -3,
            "score_percent": 90.0,
            "text": "Contents ...",
        },
    ]

    llm_bad_json = '{"answer":"1. 2 Python versions","bullets":[],"confidence":"high"}'

    with patch("src.llm.llm_answer_builder.ollama_chat", return_value=llm_bad_json):
        out = build_llm_answer(
            question="Who published the first version of Python and in what year?",
            ranked_chunks=ranked_chunks,
            cfg=cfg,
        )

    answer = out["answer"]
    assert "Guido" in answer
    assert "1991" in answer
    assert out["confidence"] == "low"
    assert out["llm_used"] is False
