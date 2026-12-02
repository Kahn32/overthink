from overthink.analysis.frontier import deltas, frontier_plot, pareto_front, point, rescue_damage


def row(pid, correct, closed=True, tokens=100):
    return {"problem_id": pid, "sample_idx": 0, "correct": correct, "closed": closed, "n_tokens": tokens, "seconds": 1.0,
            "finish_reason": "stop" if closed else "length", "rep32": 0.0}


def test_pareto_front_keeps_only_non_dominated():
    pts = [(100, 0.5), (200, 0.4), (50, 0.3), (300, 0.8), (100, 0.5)]
    assert pareto_front(pts) == [0, 2, 3, 4]


def test_rescue_and_damage_rates():
    base = [row("a", True), row("b", True), row("c", False, closed=False), row("d", False, closed=False)]
    ctrl = [row("a", True), row("b", False), row("c", True), row("d", False)]
    r = rescue_damage(base, ctrl)
    assert r["rescue_rate"] == 0.5 and r["damage_rate"] == 0.5
    assert r["n_unfinished"] == 2 and r["n_baseline_correct"] == 2


def test_deltas_and_point_and_plot(tmp_path):
    base = [row(str(i), i % 2 == 0, tokens=1000) for i in range(40)]
    ctrl = [row(str(i), i % 2 == 0, tokens=400) for i in range(40)]
    d = deltas(base, ctrl, boot=200)
    assert d["avg@k"]["diff"] == 0 and d["TPC"]["diff"] < 0 and d["TPC"]["hi"] < 0
    p = {"base": point(base, 200), "ctrl": point(ctrl, 200)}
    assert frontier_plot(p, tmp_path / "f.png").stat().st_size > 1000
