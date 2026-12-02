import math

import numpy as np
import pytest

from overthink.eval.metrics import (
    aggregate,
    bootstrap,
    is_loop,
    paired_bootstrap,
    pass_at_k,
    pass_at_k_unbiased,
    summarize,
)


def row(pid, correct, tokens=100, secs=2.0, finish="stop", closed=True, rep32=0.0):
    return {"problem_id": pid, "correct": correct, "n_tokens": tokens, "seconds": secs,
            "finish_reason": finish, "closed": closed, "rep32": rep32}


def test_pass_at_k_known_values():
    assert pass_at_k_unbiased(4, 1, 1) == pytest.approx(0.25)
    assert pass_at_k_unbiased(4, 1, 2) == pytest.approx(0.5)
    assert pass_at_k_unbiased(4, 1, 4) == pytest.approx(1.0)
    assert pass_at_k_unbiased(4, 0, 2) == 0.0
    assert pass_at_k_unbiased(4, 4, 2) == 1.0
    assert math.isnan(pass_at_k_unbiased(2, 1, 4))


def test_pass_at_1_equals_avg_at_k():
    rows = [row("a", True), row("a", False), row("b", True), row("b", True)]
    assert pass_at_k(rows, 1) == pytest.approx(summarize(rows, b=50)["avg@k"]["est"])


def test_loop_definition():
    assert is_loop(row("a", False, rep32=0.5))
    assert not is_loop(row("a", False, rep32=0.1))
    assert is_loop(row("a", False, finish="length", closed=False))
    assert not is_loop(row("a", False, finish="length", closed=True))


def test_tpc_and_spc_are_ratios_of_sums():
    rows = [row("a", True, 100, 1.0), row("a", False, 300, 3.0), row("b", True, 200, 2.0)]
    s = summarize(rows, b=50)
    assert s["TPC"]["est"] == pytest.approx(600 / 2)
    assert s["SPC"]["est"] == pytest.approx(6.0 / 2)
    assert s["mean_tokens"]["est"] == pytest.approx(200)
    assert s["median_tokens"] == 200


def test_tpc_infinite_when_nothing_correct():
    assert summarize([row("a", False)], b=20)["TPC"]["est"] == float("inf")


def test_truncation_and_loop_rates():
    rows = [row("a", False, finish="length", closed=False), row("a", True), row("b", True), row("b", True, rep32=0.9)]
    s = summarize(rows, b=50)
    assert s["trunc_rate"]["est"] == pytest.approx(0.25)
    assert s["loop_rate"]["est"] == pytest.approx(0.5)


def test_bootstrap_interval_contains_estimate_and_is_reproducible():
    rows = [row(str(i), i % 3 != 0) for i in range(60) for _ in range(2)]
    a = aggregate(rows)
    e1 = bootstrap(a, "avg@k", b=500, seed=1)
    e2 = bootstrap(a, "avg@k", b=500, seed=1)
    assert e1 == e2
    assert e1[1] <= e1[0] <= e1[2]


def test_bootstrap_width_shrinks_with_more_problems():
    rng = np.random.default_rng(0)
    small = aggregate([row(str(i), bool(rng.random() < 0.6)) for i in range(20)])
    large = aggregate([row(str(i), bool(rng.random() < 0.6)) for i in range(400)])
    ws, wl = bootstrap(small, "avg@k", 1000)[2:], bootstrap(large, "avg@k", 1000)[2:]
    assert (ws[0] - bootstrap(small, "avg@k", 1000)[1]) > (wl[0] - bootstrap(large, "avg@k", 1000)[1])


def test_paired_bootstrap_detects_known_improvement():
    base = [row(str(i), i % 2 == 0, tokens=1000) for i in range(100)]
    better = [row(str(i), (i % 2 == 0) or i % 5 == 0, tokens=500) for i in range(100)]
    d, lo, _ = paired_bootstrap(aggregate(base), aggregate(better), "avg@k", b=1000)
    assert d == pytest.approx(0.1) and lo > 0
    d_t, _, hi_t = paired_bootstrap(aggregate(base), aggregate(better), "TPC", b=500)
    assert d_t < 0 and hi_t < 0


def test_paired_bootstrap_identical_runs_give_zero():
    rows = [row(str(i), i % 2 == 0) for i in range(50)]
    d, lo, hi = paired_bootstrap(aggregate(rows), aggregate(rows), "avg@k", b=200)
    assert d == 0 and lo == 0 and hi == 0


def test_paired_uses_only_shared_problems():
    a = aggregate([row("x", True), row("y", False)])
    b = aggregate([row("y", True), row("z", True)])
    d, _, _ = paired_bootstrap(a, b, "avg@k", b=50)
    assert d == 1.0
