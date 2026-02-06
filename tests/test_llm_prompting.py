from src.llm.prompting import build_messages, build_user_prompt


def test_build_user_prompt_truncates_context():
    chunks = [
        {
            "chunk_id": "chunk-1",
            "printed_page": 1,
            "pdf_page": 5,
            "text": "A" * 120,
        },
        {
            "chunk_id": "chunk-2",
            "printed_page": 2,
            "pdf_page": 6,
            "text": "B" * 120,
        },
    ]
    prompt, used_ids = build_user_prompt("test question", chunks, max_context_chars=150)
    assert "Question:" in prompt
    assert "chunk-1" in prompt
    assert used_ids
    assert used_ids[0] == "chunk-1"


def test_build_messages_shape():
    chunks = [{"chunk_id": "chunk-1", "printed_page": 1, "pdf_page": 5, "text": "hello"}]
    messages, used = build_messages("what?", chunks, max_context_chars=1000)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert used == ["chunk-1"]
