
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from overthink.eval.metrics import summarize


def load_rows(spec: str) -> tuple[str, list[dict]]:
    label, _, dirs = spec.partition("=") if "=" in spec else (Path(spec).name, "", spec)
    rows: list[dict] = []
    for d in dirs.split(","):
        rows += [json.loads(line) for line in (Path(d) / "samples.jsonl").read_text().splitlines() if line.strip()]
    return label, rows


def fmt(m: dict, digits: int = 3) -> str:
    return f"{m['est']:.{digits}f} [{m['lo']:.{digits}f}, {m['hi']:.{digits}f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", type=Path, default=Path("results/summary"))
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    table = []
    for spec in a.runs:
        label, rows = load_rows(spec)
        s = summarize(rows, tau=a.tau, b=a.boot)
        table.append({"run": label, **s})
    cols = [("avg@k", 3), ("pass@1", 3), ("pass@4", 3), ("mean_tokens", 0), ("loop_rate", 3),
            ("trunc_rate", 3), ("TPC", 0), ("SPC", 1)]
    md = ["| run | problems | samples | " + " | ".join(c for c, _ in cols) + " | median tokens |",
          "|---|---|---|" + "---|" * (len(cols) + 1)]
    for r in table:
        cells = [fmt(r[c], d) if isinstance(r[c], dict) else f"{r[c]:.{d}f}" for c, d in cols]
        md.append(f"| {r['run']} | {r['n_problems']} | {r['n_samples']} | " + " | ".join(cells) + f" | {r['median_tokens']:.0f} |")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".md").write_text("\n".join(md) + "\n")
    with a.out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "n_problems", "n_samples", "tau", "median_tokens"]
                   + [f"{m}_{x}" for m in ("avg@k", "mean_tokens", "TPC", "SPC", "loop_rate", "trunc_rate") for x in ("est", "lo", "hi")]
                   + ["pass@1", "pass@4"])
        for r in table:
            w.writerow([r["run"], r["n_problems"], r["n_samples"], a.tau, r["median_tokens"]]
                       + [r[m][x] for m in ("avg@k", "mean_tokens", "TPC", "SPC", "loop_rate", "trunc_rate") for x in ("est", "lo", "hi")]
                       + [r["pass@1"], r["pass@4"]])
    print("\n".join(md))


if __name__ == "__main__":
    main()
