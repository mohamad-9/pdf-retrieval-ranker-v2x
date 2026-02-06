from unittest.mock import patch

from src.config import Settings
from src.llm.llm_answer_builder import build_llm_answer


def test_llm_list_output_contains_three_items():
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
            "printed_page": 3,
            "score_percent": 100.0,
            "text": "Advantages: 1. free and no licence. 2. repeatability for science. 3. speed and efficiency.",
        }
    ]

    def fake_ollama_chat(**kwargs):  # type: ignore[no-untyped-def]
        user_content = kwargs["messages"][1]["content"].lower()
        assert "free" in user_content
        assert "repeatability" in user_content
        assert "speed" in user_content
        return (
            '{"answer":"Three advantages are listed.","bullets":["free and no licence",'
            '"repeatability for science","speed and efficiency"],"confidence":"high"}'
        )

    with patch("src.llm.llm_answer_builder.ollama_chat", side_effect=fake_ollama_chat):
        out = build_llm_answer(
            question="What are the three main advantages of using Python for scientific work listed in the introduction?",
            ranked_chunks=ranked_chunks,
            cfg=cfg,
        )

    ans = out["answer"].lower()
    assert "free" in ans
    assert "repeatability" in ans
    assert "speed" in ans
