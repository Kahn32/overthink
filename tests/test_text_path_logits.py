
from __future__ import annotations

import pytest

from overthink.parity import logits_check as lc

pytestmark = pytest.mark.slow


def test_mlx_text_path_matches_hf_cpu(tmp_path):
    res = lc.run(out=tmp_path / "logits_check.json")
    for row in res["per_prompt"]:
        assert row["max_abs_diff_last_position"] < 0.5
        assert row["top1_agree_all_positions"] > 0.9
        assert row["top5_set_overlap_mean"] > 0.9
