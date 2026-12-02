from __future__ import annotations

import json
from pathlib import Path

from overthink.analysis.frontier import deltas, frontier_plot, point, rescue_damage
from overthink.analysis.rq import load_rows

BENCH = ["math500_subset", "amc23", "aime"]
RUNS = {
    "baseline 4-bit": "r1_4bit",
    "budget 1k": "c_b1k", "budget 2k": "c_b2k", "budget 4k": "c_b4k", "budget 6k": "c_b6k",
    "loop exit (never fires)": "c_loop", "entropy exit (tuned)": "c_ent", "budget 1k + loop": "c_comb",
    "loop exit tau 0.05 (exploratory)": "x_loop_t005",
}
EXTRA = {"Instruct 4-bit": "r5_instruct_4bit", "8-bit Reasoning": "r2_8bit"}


def rows_for(prefix: str, benches: list[str]) -> list[dict]:
    dirs = [f"results/{prefix}__{b}" for b in benches if Path(f"results/{prefix}__{b}/samples.jsonl").exists()]
    return load_rows(*dirs) if dirs else []


def main() -> None:
    boot = 10000
    benches = ["math500_subset", "amc23"]
    runs = {k: rows_for(p, benches) for k, p in {**RUNS, **EXTRA}.items()}
    runs = {k: v for k, v in runs.items() if v}
    base = runs["baseline 4-bit"]
    out: dict = {"set": "MATH-500 subset (40) + AMC 2023 (16), 1 sample each, 8192-token cap (answer phase after a forced exit: 64 tokens)", "runs": {}}
    pts = {}
    for k, rs in runs.items():
        entry = {"n": len(rs), "point": point(rs, 5000)}
        if k != "baseline 4-bit":
            entry["vs_baseline"] = deltas(base, rs, boot)
            if k in RUNS:
                entry["rescue_damage"] = rescue_damage(base, rs)
        fired = [r for r in rs if (r.get("extra") or {}).get("replay") == "fired"]
        entry["fired"] = len(fired)
        out["runs"][k] = entry
        if k not in ("entropy exit (tuned)", "loop exit tau 0.05 (exploratory)"):
            pts[k] = entry["point"]
    Path("results/summary").mkdir(parents=True, exist_ok=True)
    Path("results/summary/phase4_tables.json").write_text(json.dumps(out, indent=1))
    frontier_plot(pts, Path("results/summary/frontier.png"), "Accuracy vs cost on a laptop (56 problems, 1 sample each)")
    print(f"{'run':34s} fired  acc      dAcc[CI]            TPC    dTPC[CI]             rescue damage")
    for k, e in out["runs"].items():
        p = e["point"]
        v = e.get("vs_baseline")
        rd = e.get("rescue_damage")
        da = f"{v['avg@k']['diff']:+.3f} [{v['avg@k']['lo']:+.3f},{v['avg@k']['hi']:+.3f}]" if v else "-"
        dt = f"{v['TPC']['diff']:+.0f} [{v['TPC']['lo']:+.0f},{v['TPC']['hi']:+.0f}]" if v else "-"
        print(f"{k:34s} {e['fired']:4d}  {p['acc']:.3f}  {da:24s} {p['tpc']:6.0f}  {dt:24s} {rd['rescue_rate'] if rd else '-'} {rd['damage_rate'] if rd else '-'}")


if __name__ == "__main__":
    main()
