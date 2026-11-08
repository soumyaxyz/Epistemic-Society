from simulator.evaluation.copy_audit import N, grams, norm


def test_norm_collapses_case_and_whitespace():
    assert norm("Hi  Mark -\r\n\nYou're  RIGHT.") == "hi mark - you're right."


def test_grams_are_word_level_and_length_n():
    g = grams(" ".join(f"w{i}" for i in range(N + 2)))
    assert len(g) == 3 and all(len(x) == N for x in g)
    assert grams("too short") == []
