from src.eval_answer_metrics import normalize_answer


def test_normalize_keeps_command_chars():
    raw = "Conda create -n bpes python=3. 6 spyder!"
    got = normalize_answer(raw)
    assert got == "conda create -n bpes python=3.6 spyder"


def test_normalize_collapses_spaces():
    raw = "  Guido   Van   Rossum   1991  "
    got = normalize_answer(raw)
    assert got == "guido van rossum 1991"
