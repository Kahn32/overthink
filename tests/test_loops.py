import numpy as np
import pytest

from overthink.eval.loops import rep_n, rep_n_naive


def test_short_sequence_is_zero():
    assert rep_n([1, 2, 3], 32) == 0.0


def test_all_distinct_is_zero():
    assert rep_n(list(range(200)), 8) == 0.0


def test_constant_sequence_is_almost_one():

    assert rep_n([7] * 100, 10) == pytest.approx(90 / 91)


def test_planted_repeat_value():
    block = list(range(50))
    seq = block + block
    assert rep_n(seq, 10) == pytest.approx(41 / 91)


def test_token_zero_counts():
    assert rep_n([0] * 20, 5) == pytest.approx(15 / 16)


@pytest.mark.parametrize("seed", range(8))
def test_matches_naive_on_random_sequences(seed):
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 6, size=300).tolist()
    assert rep_n(s, 4) == pytest.approx(rep_n_naive(s, 4))


def test_naive_short_sequence_is_zero():
    assert rep_n_naive([1, 2], 5) == 0.0
