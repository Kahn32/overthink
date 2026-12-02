import numpy as np

from overthink.controllers.core import (
    EOS,
    THINK_CLOSE,
    THINK_OPEN,
    ExitController,
    LoopExit,
    ThinkBudget,
)
from overthink.controllers.replay import assemble, fire_point

CUE = [901, 902]


def trace(n_think, close=True):
    rng = np.random.default_rng(0)
    return [THINK_OPEN, *rng.integers(100, 9000, n_think).tolist(), *([THINK_CLOSE, 5, 6] if close else [])]


def live_fire(ids, make_trigger):
    ctrl = ExitController(make_trigger(), CUE)
    last = None
    for i, t in enumerate(ids):
        if ctrl.next_forced(last, None) is not None:
            return i
        last = t
    return None


def test_budget_fire_point_matches_live_controller():
    ids = trace(500)
    assert fire_point(ids, lambda: ThinkBudget(100), CUE) == 101 == live_fire(ids, lambda: ThinkBudget(100))


def test_no_fire_when_model_closes_first():
    assert fire_point(trace(50), lambda: ThinkBudget(100), CUE) is None


def test_budget_at_exact_length_fires_at_end_of_unclosed_trace():
    ids = trace(100, close=False)
    assert fire_point(ids, lambda: ThinkBudget(100), CUE) == 101


def test_loop_fire_point_equals_live():
    rng = np.random.default_rng(1)
    blk = rng.integers(100, 9000, 40).tolist()
    ids = [THINK_OPEN, *rng.integers(100, 9000, 300).tolist(), *(blk * 20), THINK_CLOSE, 7]
    mk = lambda: LoopExit(n=16, window=256, every=32, tau=0.3)
    assert fire_point(ids, mk, CUE) == live_fire(ids, mk) and fire_point(ids, mk, CUE) is not None


def test_assemble_layout():
    out = assemble([34, 7, 8], CUE, [3, 4, EOS])
    assert out == [34, 7, 8, THINK_CLOSE, *CUE, 3, 4, EOS]
