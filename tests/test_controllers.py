import numpy as np
import pytest

from overthink.controllers.core import (
    EOS,
    THINK_CLOSE,
    THINK_OPEN,
    Combined,
    EntropyExit,
    ExitController,
    LoopExit,
    ThinkBudget,
)
from overthink.eval.loops import rep_n

CUE = [901, 902, 903]


def drive(ctrl: ExitController, stream: list[int], entropies: list[float] | None = None, max_steps: int = 5000):
    out, first_forced, i = [], None, 0
    last, ent = None, None
    for step in range(max_steps):
        forced = ctrl.next_forced(last, ent)
        if forced is not None:
            first_forced = step if first_forced is None else first_forced
            tok = forced
        else:
            if i >= len(stream):
                break
            tok = stream[i]
            ent = entropies[i] if entropies else None
            i += 1
        out.append(tok)
        last = tok
        if tok == EOS:
            break
    return out, first_forced


def planted(n_clean=400, block=40, reps=30, seed=0):
    rng = np.random.default_rng(seed)
    clean = rng.integers(100, 100000, n_clean).tolist()
    blk = rng.integers(100, 100000, block).tolist()
    return [THINK_OPEN, *clean, *(blk * reps)]


def test_budget_fires_exactly_at_B_and_injects_close_then_cue():
    stream = [THINK_OPEN] + list(range(1000, 1300))
    ctrl = ExitController(ThinkBudget(100), CUE, answer_budget=5)
    out, first = drive(ctrl, stream)
    assert first == 101
    assert out[101 : 101 + 1 + len(CUE)] == [THINK_CLOSE, *CUE]
    assert len(ctrl.events) == 1 and ctrl.events[0]["controller"] == "budget"
    assert ctrl.events[0]["fired_at_think_token"] == 100


def test_budget_does_not_fire_if_model_closes_first():
    stream = [THINK_OPEN, *range(1000, 1050), THINK_CLOSE, 7, 8, 9]
    ctrl = ExitController(ThinkBudget(100), CUE)
    out, first = drive(ctrl, stream)
    assert first is None and not ctrl.fired and out == stream


def test_answer_budget_then_eos():
    stream = [THINK_OPEN, *range(1000, 1300), *range(2000, 2200)]
    ctrl = ExitController(ThinkBudget(10), CUE, answer_budget=4)
    out, _ = drive(ctrl, stream)

    assert out[-1] == EOS
    close_at = out.index(THINK_CLOSE)
    assert len(out) - close_at - 1 == len(CUE) + 4 + 1


def test_loop_exit_fires_after_planted_repeat_and_within_one_check_interval():
    stream = planted()
    trig = LoopExit(n=16, window=256, every=32, tau=0.3)
    ctrl = ExitController(trig, CUE)
    _, first = drive(ctrl, stream)
    assert first is not None
    fired_at = ctrl.events[0]["fired_at_think_token"]

    think = stream[1:]
    expected = next(k for k in range(32, len(think) + 1, 32) if rep_n(think[max(0, k - 256) : k], 16) > 0.3)
    assert fired_at == expected
    assert fired_at > 400


def test_loop_exit_does_not_fire_on_non_repeating_text():
    rng = np.random.default_rng(1)
    stream = [THINK_OPEN, *rng.integers(100, 100000, 3000).tolist(), THINK_CLOSE, 5]
    ctrl = ExitController(LoopExit(n=16, window=256, every=32, tau=0.3), CUE)
    out, first = drive(ctrl, stream)
    assert first is None and out == stream


def test_loop_exit_does_not_fire_on_short_natural_repetition():

    rng = np.random.default_rng(2)
    phrase = rng.integers(100, 100000, 20).tolist()
    stream = [THINK_OPEN, *rng.integers(100, 100000, 300).tolist(), *phrase, *phrase,
              *rng.integers(100, 100000, 300).tolist(), THINK_CLOSE]
    ctrl = ExitController(LoopExit(n=16, window=256, every=32, tau=0.3), CUE)
    _, first = drive(ctrl, stream)
    assert first is None


def test_entropy_exit_needs_low_entropy_and_repetition():
    stream = planted()
    low = [0.05] * len(stream)
    high = [2.0] * len(stream)
    trig = lambda: EntropyExit(window=128, h=0.3, n=16, tau=0.3, every=32)
    _, f_low = drive(ExitController(trig(), CUE), stream, low)
    _, f_high = drive(ExitController(trig(), CUE), stream, high)
    assert f_low is not None and f_high is None
    rng = np.random.default_rng(3)
    clean = [THINK_OPEN, *rng.integers(100, 100000, 800).tolist()]
    _, f_clean = drive(ExitController(trig(), CUE), clean, [0.05] * len(clean))
    assert f_clean is None


def test_combined_fires_on_earliest_trigger():
    stream = planted()
    comb = Combined([ThinkBudget(100), LoopExit(n=16, window=256, every=32, tau=0.3)])
    ctrl = ExitController(comb, CUE)
    drive(ctrl, stream)
    assert ctrl.events[0]["fired_at_think_token"] == 100


def test_controller_fires_only_once():
    stream = [THINK_OPEN, *range(1000, 1500)]
    ctrl = ExitController(ThinkBudget(10), CUE, answer_budget=50)
    drive(ctrl, stream)
    assert len(ctrl.events) == 1


def test_forced_ids_decode_to_the_expected_close_marker():

    assert THINK_CLOSE == 35 and THINK_OPEN == 34
    ctrl = ExitController(ThinkBudget(1), [])
    out, _ = drive(ctrl, [THINK_OPEN, 50, 51], None)
    assert out[2] == THINK_CLOSE


@pytest.mark.parametrize("b", [1, 2, 64, 1000])
def test_budget_exact_for_various_b(b):
    stream = [THINK_OPEN, *range(1000, 1000 + b + 50)]
    ctrl = ExitController(ThinkBudget(b), CUE)
    out, first = drive(ctrl, stream)
    assert out[1 + b] == THINK_CLOSE and first == 1 + b


def test_build_trigger_from_config():
    from overthink.controllers.build import build_trigger, needs_entropy

    t = build_trigger({"type": "combined", "triggers": [{"type": "budget", "budget": 5}, {"type": "entropy"}]})
    assert isinstance(t, Combined) and isinstance(t.triggers[0], ThinkBudget) and t.triggers[0].budget == 5
    assert needs_entropy({"type": "combined", "triggers": [{"type": "budget", "budget": 5}, {"type": "entropy"}]})
    assert not needs_entropy({"type": "loop"})
    with pytest.raises(ValueError):
        build_trigger({"type": "nope"})
