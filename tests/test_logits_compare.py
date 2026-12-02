
import numpy as np

from overthink.parity.logits_check import compare


def test_identical_logits_agree_fully():
    x = np.random.default_rng(0).normal(size=(6, 50)).astype(np.float32)
    row = compare([x], [x.copy()])["per_prompt"][0]
    assert row["max_abs_diff_all_positions"] == 0.0
    assert row["top1_agree_all_positions"] == 1.0
    assert row["top5_identical_last_position"] is True


def test_swapped_top1_is_detected():
    x = np.zeros((1, 10), dtype=np.float32)
    x[0, 3] = 5.0
    y = x.copy()
    y[0, 3], y[0, 7] = 0.0, 5.0
    row = compare([x], [y])["per_prompt"][0]
    assert row["top1_agree_all_positions"] == 0.0
    assert row["max_abs_diff_all_positions"] == 5.0
