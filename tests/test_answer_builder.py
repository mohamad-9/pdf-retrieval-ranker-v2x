from src.answer_builder import build_answer


def test_build_answer_basic():
    question = "Who wrote the guide?"
    ranked = [
        {
            "chunk_id": "c1",
            "pdf_page": 2,
            "printed_page": 2,
            "score_percent": 90.0,
            "text": "Alice Smith wrote the guide in 2020.",
        },
        {
            "chunk_id": "c2",
            "pdf_page": 3,
            "printed_page": 3,
            "score_percent": 70.0,
            "text": "Table of contents ....",
        },
    ]

    out = build_answer(question, ranked, max_citations=2)

    assert out["answer"]
    assert len(out["citations"]) <= 2
    assert out["confidence"] in {"high", "medium", "low"}


def test_factoid_contains_name_and_year():
    question = "Who published the first version of Python and in what year?"
    ranked = [
        {
            "chunk_id": "c17",
            "pdf_page": 7,
            "printed_page": 3,
            "score_percent": 100.0,
            "text": "The Python interpreter ... Guido Van Rossum published the first version of Python code (version 0.9.0) in February 1991. The creation was influenced by ABC.",
        },
        {
            "chunk_id": "c01",
            "pdf_page": 1,
            "printed_page": -3,
            "score_percent": 80.0,
            "text": "Table of contents ....",
        },
    ]
    out = build_answer(question, ranked, max_citations=2)
    assert "Guido" in out["answer"]
    assert "1991" in out["answer"]
    assert out["confidence"] in {"high", "medium"}


def test_command_intent_picks_exact_command():
    question = "What is the specific command listed to create the 'bpes' environment with Python 3.6?"
    ranked = [
        {
            "chunk_id": "c30",
            "pdf_page": 10,
            "printed_page": 6,
            "score_percent": 95.0,
            "text": "To create the environment for this course run: conda create -n bpes python=3.6 spyder",
        },
        {
            "chunk_id": "c20",
            "pdf_page": 2,
            "printed_page": -2,
            "score_percent": 70.0,
            "text": "Other text without the command",
        },
    ]

    out = build_answer(question, ranked, max_citations=2)
    assert "conda create -n bpes python=3.6 spyder" in out["answer"]
    assert out["confidence"] in {"high", "medium"}
