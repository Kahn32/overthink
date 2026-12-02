import numpy as np
import pytest

from overthink.analysis.figures import accuracy_vs_length, entropy_traces, length_histograms
from overthink.analysis.rq import compare_runs, first_divergence, paper_comparison, rq1_row
from overthink.analysis.tau import calibrate, prf


def row(pid, correct, tokens=100, finish="stop", closed=True, rep32=0.0, source="aime2024", ent=None):
    return {"problem_id": pid, "correct": correct, "n_tokens": tokens, "seconds": 1.0, "finish_reason": finish,
            "closed": closed, "rep32": rep32, "source": source, "entropy_blocks": ent}


def test_first_divergence():
    assert first_divergence([1, 2, 3], [1, 2, 4]) == {"identical_prefix": False, "index": 2, "relative": 2 / 3, "len_a": 3, "len_b": 3}
    d = first_divergence([1, 2, 3], [1, 2, 3, 4])
    assert d["identical_prefix"] and d["index"] is None


def test_prf_known_values():
    pred = np.array([1, 1, 0, 0, 1], dtype=bool)
    truth = np.array([1, 0, 0, 1, 1], dtype=bool)
    r = prf(pred, truth)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == pytest.approx(2 / 3)


def test_calibrate_finds_the_separating_threshold():
    rows = [row(str(i), False, rep32=0.8) for i in range(10)] + [row(str(i + 10), True, rep32=0.1) for i in range(10)]
    truth = [True] * 10 + [False] * 10
    out = calibrate(rows, truth)
    assert 0.1 <= out["best_tau"] < 0.8
    assert out["best"]["precision"] == 1.0 and out["best"]["recall"] == 1.0
    assert out["n"] == 20 and out["n_loops"] == 10


def test_calibrate_counts_truncation_without_close_as_loop_in_full_detector():
    rows = [row("a", False, finish="length", closed=False, rep32=0.0), row("b", True, rep32=0.0)]
    t = calibrate(rows, [True, False], grid=np.array([0.3]))["table"][0]
    assert t["full"]["recall"] == 1.0 and np.isnan(t["rep32_only"]["precision"])


def test_rq1_row_has_all_columns():
    rows = [row(str(i), i % 2 == 0, tokens=100 + i) for i in range(20) for _ in range(4)]
    r = rq1_row("x", rows, b=50)
    for k in ["avg@k", "pass@1", "pass@4", "mean_tokens", "median_tokens", "loop_rate", "trunc_rate", "TPC", "SPC"]:
        assert k in r


def test_paper_comparison_only_for_aime_and_reports_k():
    rows = [row(str(i), i < 3, source="aime2024") for i in range(5) for _ in range(4)] + [row("m", True, source="math500")]
    out = paper_comparison(rows)
    assert len(out) == 1 and out[0]["benchmark"] == "aime2024" and out[0]["paper_pass@16"] == 77.5
    assert set(out[0]["ours"]) == {"pass@1", "pass@2", "pass@4"}


def test_compare_runs_detects_shorter_and_reports_ks():
    a = [row(str(i), i % 2 == 0, tokens=2000 + (i % 7) * 100) for i in range(60)]
    b = [row(str(i), i % 2 == 0, tokens=1000 + (i % 7) * 100) for i in range(60)]
    out = compare_runs(a, b, boot=200)
    assert out["mean_tokens"]["diff"] == pytest.approx(-1000) and out["mean_tokens"]["hi"] < 0
    assert out["avg@k"]["diff"] == 0
    assert out["length_ks"]["pvalue"] < 0.001 and out["length_ks"]["median_a"] > out["length_ks"]["median_b"]


def test_figures_are_written(tmp_path):
    runs = {"4bit": [row(str(i), i % 2 == 0, tokens=500 + 50 * i, ent=[1.0, 0.5, 0.2]) for i in range(30)],
            "8bit": [row(str(i), True, tokens=400 + 40 * i, rep32=0.9, ent=[0.1, 0.1]) for i in range(30)]}
    assert length_histograms(runs, tmp_path / "h.png").stat().st_size > 1000
    assert accuracy_vs_length(runs, tmp_path / "s.png").stat().st_size > 1000
    assert entropy_traces(runs["4bit"] + runs["8bit"], tmp_path / "e.png").stat().st_size > 1000


def test_compare_runs_uses_only_shared_problems():
    a = [row("x", True, tokens=100), row("y", True, tokens=100), row("only_a", True, tokens=9999)]
    b = [row("x", True, tokens=50), row("y", True, tokens=50), row("only_b", True, tokens=1)]
    out = compare_runs(a, b, boot=50)
    assert out["n_shared_problems"] == 2 and out["length_ks"]["median_a"] == 100 and out["length_ks"]["median_b"] == 50
