
from __future__ import annotations

import argparse
import json
from pathlib import Path

from overthink.analysis.figures import accuracy_vs_length, entropy_traces, length_histograms
from overthink.analysis.rq import compare_runs, load_rows, paper_comparison, rq1_row

RUNS = {
    "R1 reasoning 4-bit": "r1_4bit",
    "R2 reasoning 8-bit": "r2_8bit",
    "R3 reasoning 6-bit": "r3_6bit",
    "R4 reasoning 4-bit, top-p 0.95": "r4_4bit_card",
    "R5 instruct 4-bit": "r5_instruct_4bit",
}
BENCH = ["math500_subset", "amc23", "aime"]


def run_rows(prefix: str) -> list[dict]:
    dirs = [Path("results") / f"{prefix}__{b}" for b in BENCH if (Path("results") / f"{prefix}__{b}" / "samples.jsonl").exists()]
    return load_rows(*dirs) if dirs else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    out = Path("results/phase3")
    out.mkdir(parents=True, exist_ok=True)
    data = {label: run_rows(p) for label, p in RUNS.items()}
    data = {k: v for k, v in data.items() if v}
    table = [rq1_row(k, v, a.tau, a.boot) for k, v in data.items()]
    (out / "rq1.json").write_text(json.dumps(table, indent=1))
    per_source = {}
    for k, v in data.items():
        for src in sorted({r["source"] for r in v}):
            rs = [r for r in v if r["source"] == src]
            per_source[f"{k} | {src}"] = rq1_row(f"{k} | {src}", rs, a.tau, a.boot)
    (out / "rq1_per_source.json").write_text(json.dumps(per_source, indent=1))
    if "R1 reasoning 4-bit" in data:
        (out / "paper_comparison.json").write_text(json.dumps(paper_comparison(data["R1 reasoning 4-bit"]), indent=1))
    base = data.get("R1 reasoning 4-bit")
    rq2 = {}
    for k in ("R2 reasoning 8-bit", "R3 reasoning 6-bit", "R4 reasoning 4-bit, top-p 0.95"):
        if base and k in data:
            rq2[f"{k} vs R1"] = compare_runs(base, data[k], a.tau, a.boot)
    (out / "rq2.json").write_text(json.dumps(rq2, indent=1))
    quant = {k: v for k, v in data.items() if k.startswith(("R1", "R2", "R3"))}
    if quant:
        length_histograms(quant, out / "length_hist.png")
        accuracy_vs_length(quant, out / "acc_vs_length.png")
    if base and any(r.get("entropy_blocks") for r in base):
        entropy_traces(base, out / "entropy_traces.png", tau=a.tau)
    print(json.dumps({k: {m: v[m]["est"] if isinstance(v[m], dict) else v[m] for m in ("avg@k", "mean_tokens", "loop_rate", "trunc_rate")}
                      for k, v in ((r["run"], r) for r in table)}, indent=1))


if __name__ == "__main__":
    main()
