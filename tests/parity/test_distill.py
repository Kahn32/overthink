import pytest

from overthink.distill.dataset import EOS, PretokDataset
from overthink.distill.select import select


def row(pid, idx, n, correct=True, closed=True, rep32=0.0, ids=None):
    return {"problem_id": pid, "sample_idx": idx, "n_tokens": n, "correct": correct, "closed": closed,
            "rep32": rep32, "finish_reason": "stop", "output_ids": ids or [34, 5, 35, 6]}


def test_select_shortest_correct_non_looping():
    rows = [row("a", 0, 900), row("a", 1, 400), row("a", 2, 100, correct=False), row("a", 3, 200, rep32=0.9),
            row("b", 0, 300, closed=False), row("b", 1, 500, correct=False)]
    out = select(rows)
    assert [r["sample_idx"] for r in out["short"]] == [1]
    assert out["dropped"] == ["b"]
    assert out["stats"]["kept"] == 1 and out["stats"]["dropped"] == 1


def test_rand_control_uses_same_problems_and_only_eligible_samples():
    rows = [row(p, i, 100 * (i + 1)) for p in "abc" for i in range(4)] + [row("c", 4, 50, correct=False)]
    out = select(rows, seed=1)
    assert [r["problem_id"] for r in out["rand"]] == [r["problem_id"] for r in out["short"]]
    assert all(r["correct"] for r in out["rand"])
    assert out["stats"]["mean_tokens_short"] <= out["stats"]["mean_tokens_rand"]


def test_select_max_tokens_filter():
    out = select([row("a", 0, 5000), row("a", 1, 7000)], max_tokens=4000)
    assert out["short"] == [] and out["dropped"] == ["a"]


def test_dataset_layout_and_mask_offset():
    rows = [row("a", 0, 4, ids=[34, 7, 8, 35, 9])]
    ds = PretokDataset(rows, lambda r: [1, 17, 99, 4])
    ids, offset = ds.process(ds[0])
    assert ids == [1, 17, 99, 4, 34, 7, 8, 35, 9, EOS] and offset == 4
    assert ids[offset] == 34


def test_dataset_skips_malformed_and_too_long():
    rows = [row("a", 0, 3, ids=[7, 8, 9]), row("b", 0, 3, ids=[34, 7, 8]), row("c", 0, 3, ids=[34, 7, 35, 9])]
    assert len(PretokDataset(rows, lambda r: [1])) == 1
    assert len(PretokDataset(rows, lambda r: [1] * 10, max_len=8)) == 0


def test_training_ids_equal_inference_prompt_plus_generation(ctx):
    from mlx_lm.tokenizer_utils import load

    from overthink.eval.prompts import build_prompt_ids

    tok = load(ctx.mlx_dir)
    prompt = build_prompt_ids(tok, "What is 2+3?")
    gen = [34, 3635, 35, 1054]
    ds = PretokDataset([row("a", 0, 4, ids=gen)], lambda r: prompt)
    ids, offset = ds.process(ds[0])
    assert ids[:offset] == prompt and ids[offset:] == gen + [EOS]
    assert prompt[0] == 1 and prompt[-1] == 4 and 34 in prompt and 35 in prompt


pytest.importorskip("mlx_lm")
