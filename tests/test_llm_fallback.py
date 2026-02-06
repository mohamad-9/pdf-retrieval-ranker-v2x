from unittest.mock import patch

from src.config import Settings
from src.llm.llm_answer_builder import build_llm_answer
from src.llm.ollama_client import OllamaClientError


def test_llm_fallback_when_ollama_unavailable():
    cfg = Settings(
        llm_enabled=True,
        llm_provider="ollama",
        llm_base_url="http://127.0.0.1:11434",
        llm_model="llama3.2:3b",
        llm_timeout_s=5,
        llm_max_context_chars=1000,
        llm_temperature=0.0,
    )
    ranked_chunks = [
        {
            "chunk_id": "chunk-0017",
            "pdf_page": 7,
            "printed_page": 3,
            "score_percent": 100.0,
            "text": "Guido Van Rossum published the first version of Python in February 1991.",
        }
    ]

    with patch("src.llm.llm_answer_builder.ollama_chat", side_effect=OllamaClientError("offline")):
        out = build_llm_answer("Who published the first version of Python?", ranked_chunks, cfg)

    assert out["citations"]
    assert out["confidence"] == "low"
    assert out["llm"]["provider"] == "ollama"
