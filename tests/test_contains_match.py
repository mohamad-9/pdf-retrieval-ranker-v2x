from src.eval_answer_metrics import normalize_answer


def test_contains_match_positive():
    expected = "conda create -n bpes python=3.6 spyder"
    predicted = "conda create -n bpes python=3.6 spyder\n\nAnswer is generated from retrieved PDF text (retrieval-first, no LLM)."
    assert normalize_answer(expected) in normalize_answer(predicted)


def test_contains_match_negative():
    expected = "from math import pi"
    predicted = "import math"
    assert normalize_answer(expected) not in normalize_answer(predicted)
