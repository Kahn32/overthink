from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from overthink.analysis.frontier import deltas, point
from overthink.analysis.rq import load_rows

RUNS = {"baseline": "r1_4bit", "d_short": "d_short", "d_rand": "d_rand"}


def main() -> None:
    runs = {k: load_rows(f"results/{v}__math500_subset") for k, v in RUNS.items()}
    ids = set.intersection(*[{r["problem_id"] for r in rs} for rs in runs.values()])
    runs = {k: [r for r in rs if r["problem_id"] in ids] for k, rs in runs.items()}
    out: dict = {"problems": len(ids), "points": {k: point(rs, 5000) for k, rs in runs.items()}, "paired": {}}
    for a, b in [("baseline", "d_short"), ("baseline", "d_rand"), ("d_rand", "d_short")]:
        out["paired"][f"{b} minus {a}"] = deltas(runs[a], runs[b], 10000)
    others = {"budget 4k": "c_b4k", "8-bit Reasoning": "r2_8bit", "Instruct 4-bit": "r5_instruct_4bit"}
    for k, v in others.items():
        rs = [r for r in load_rows(f"results/{v}__math500_subset") if r["problem_id"] in ids]
        out["points"][k] = point(rs, 5000)
        out["paired"][f"d_short minus {k}"] = deltas(rs, runs["d_short"], 10000)
    Path("results/summary/phase5_tables.json").write_text(json.dumps(out, indent=1))
    chart(out["points"], Path("assets/same40.png"))
    print(json.dumps(out, indent=1))


def chart(points: dict, path: Path) -> None:
    labels = {"d_rand": "Fine-tuned on random correct answers", "baseline": "Untouched 4-bit model",
              "8-bit Reasoning": "8-bit instead of 4-bit", "Instruct 4-bit": "Instruct model (not Reasoning)",
              "d_short": "Fine-tuned on short correct answers", "budget 4k": "Stop thinking at 4,000 tokens"}
    keys = list(labels)
    acc = [100 * points[k]["acc"] for k in keys]
    err = [[a - 100 * points[k]["acc_lo"] for a, k in zip(acc, keys)], [100 * points[k]["acc_hi"] - a for a, k in zip(acc, keys)]]
    colors = ["#c0504d" if k == "d_rand" else "#8c8c8c" if k == "baseline" else "#3b73b9" for k in keys]
    fig, ax = plt.subplots(figsize=(8.5, 3.8), dpi=160)
    ax.barh([labels[k] for k in keys], acc, xerr=err, color=colors, capsize=3, error_kw={"lw": 1})
    for i in range(len(keys)):
        ax.text(2, i, f"{acc[i]:g}%", va="center", color="white", fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("correct out of 40 MATH problems (%), 95% bootstrap interval")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
