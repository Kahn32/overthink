import json

import pytest

from overthink.eval.backends import (
    BudgetError,
    MistralApiBackend,
    kv_bytes_per_token,
    max_safe_batch,
)
from overthink.eval.data import Problem, expected_length_rank, normalize_gold


@pytest.mark.parametrize(("raw", "want"), [("023", "23"), ("27.0", "27"), ("-3.0", "-3"), ("0", "0"),
                                           ("104", "104"), ("\\frac{1}{2}", "\\frac{1}{2}"), (5, "5")])
def test_normalize_gold(raw, want):
    assert normalize_gold(raw) == want


def test_kv_bytes_per_token_matches_this_models_config(tmp_path):
    cfg = {"text_config": {"num_hidden_layers": 26, "num_key_value_heads": 8, "head_dim": 128}}
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))
    assert kv_bytes_per_token(p) == 2 * 26 * 8 * 128 * 2 == 106496


def test_kv_bytes_falls_back_to_hidden_over_heads(tmp_path):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"num_hidden_layers": 2, "num_key_value_heads": 2, "hidden_size": 64, "num_attention_heads": 4}))
    assert kv_bytes_per_token(p) == 2 * 2 * 2 * 16 * 2


def test_max_safe_batch_shrinks_with_cap_and_weights():
    kv = 106496
    assert max_safe_batch(kv, 16384, 400, 2.8) == 3
    assert max_safe_batch(kv, 16384, 400, 7.8) == 1
    assert max_safe_batch(kv, 2048, 400, 2.8) == 8
    assert max_safe_batch(kv, 16384, 400, 20.0) == 1


def test_length_rank_orders_sources():
    mk = lambda s, lvl="0": Problem("x", s, "q", "1", {"level": lvl})
    assert expected_length_rank(mk("aime2024")) > expected_length_rank(mk("amc23")) > expected_length_rank(mk("math500", "5"))
    assert expected_length_rank(mk("math500", "5")) > expected_length_rank(mk("math500", "1"))


def test_api_backend_refuses_without_budget_or_confirmation():
    with pytest.raises(BudgetError):
        MistralApiBackend("m", 0.1, 0.1, cap_usd=0.0, confirmed=True)
    with pytest.raises(BudgetError):
        MistralApiBackend("m", 0.1, 0.1, cap_usd=1.0, confirmed=False)
