from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from overthink.eval.metrics import METRICS, aggregate, bootstrap, paired_bootstrap


def pareto_front(points: list[tuple[float, float]]) -> list[int]:
    keep = []
    for i, (c, a) in enumerate(points):
        dominated = any((c2 <= c and a2 >= a) and (c2 < c or a2 > a) for j, (c2, a2) in enumerate(points) if j != i)
        if not dominated:
            keep.append(i)
    return keep


def point(rows: list[dict], boot: int = 5000) -> dict:
    a = aggregate(rows)
    acc = bootstrap(a, "avg@k", boot)
    tpc = bootstrap(a, "TPC", boot)
    return {"acc": acc[0], "acc_lo": acc[1], "acc_hi": acc[2], "tpc": tpc[0], "tpc_lo": tpc[1], "tpc_hi": tpc[2]}


def rescue_damage(base: list[dict], other: list[dict]) -> dict:
    ob = {(r["problem_id"], r["sample_idx"]): r for r in other}
    pairs = [(r, ob[(r["problem_id"], r["sample_idx"])]) for r in base if (r["problem_id"], r["sample_idx"]) in ob]
    unfinished = [(b, o) for b, o in pairs if not b["closed"]]
    correct = [(b, o) for b, o in pairs if b["correct"]]
    return {
        "n_unfinished": len(unfinished),
        "rescue_rate": sum(o["correct"] for _, o in unfinished) / len(unfinished) if unfinished else float("nan"),
        "n_baseline_correct": len(correct),
        "damage_rate": sum(not o["correct"] for _, o in correct) / len(correct) if correct else float("nan"),
    }


def deltas(base: list[dict], other: list[dict], boot: int = 5000) -> dict:
    ga, gb = aggregate(base), aggregate(other)
    out = {}
    for m in ("avg@k", "TPC", "SPC", "loop_rate", "mean_tokens"):
        d, lo, hi = paired_bootstrap(ga, gb, m, boot)
        out[m] = {"base": METRICS[m](ga), "other": METRICS[m](gb), "diff": d, "lo": lo, "hi": hi}
    return out


def frontier_plot(points: dict[str, dict], out: Path, title: str = "") -> Path:
    groups: dict[tuple[float, float], list[str]] = {}
    for k, p in points.items():
        groups.setdefault((round(p["tpc"], 1), round(p["acc"], 4)), []).append(k)
    labels = [(" = ".join(v), points[v[0]]) for v in groups.values()]
    xy = [(p["tpc"], p["acc"]) for _, p in labels]
    front = set(pareto_front(xy))
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (name, p) in enumerate(labels):
        ax.errorbar(p["tpc"], p["acc"], yerr=[[p["acc"] - p["acc_lo"]], [p["acc_hi"] - p["acc"]]], fmt="o",
                    color="C3" if i in front else "C0", capsize=3, zorder=3)
        ax.annotate(name, (p["tpc"], p["acc"]), textcoords="offset points", xytext=(7, 6), fontsize=8, wrap=True)
    fx = sorted(xy[i] for i in front)
    ax.plot([c for c, _ in fx], [a for _, a in fx], "--", color="C3", lw=1, zorder=2)
    ax.set_xscale("log")
    ax.set_xlabel("tokens per correct answer (log scale, lower is better)")
    ax.set_ylabel("accuracy (avg@1, 95% bootstrap CI)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
