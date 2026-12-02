
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from overthink.eval.metrics import DEFAULT_TAU, aggregate, paired_bootstrap, pass_at_k, summarize

PAPER_TABLE5_3B = {"aime2024": 77.5, "aime2025": 72.1}


def load_rows(*dirs: str | Path) -> list[dict]:
    rows: list[dict] = []
    for d in dirs:
        p = Path(d) / "samples.jsonl"
        rows += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return rows


def by_source(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["source"], []).append(r)
    return out


def rq1_row(label: str, rows: list[dict], tau: float = DEFAULT_TAU, b: int = 10000) -> dict:
    s = summarize(rows, tau=tau, ks=(1, 2, 4), b=b)
    return {"run": label, "tau": tau, **s}


def paper_comparison(rows: list[dict], k_max: int = 4) -> list[dict]:
    out = []
    for src, paper in PAPER_TABLE5_3B.items():
        rs = by_source(rows).get(src)
        if not rs:
            continue
        n = max(len([r for r in rs if r["problem_id"] == pid]) for pid in {r["problem_id"] for r in rs})
        ks = [k for k in (1, 2, 4, 8, 16) if k <= min(n, k_max if k_max else n)]
        out.append({"benchmark": src, "problems": len({r["problem_id"] for r in rs}), "samples_per_problem": n,
                    "ours": {f"pass@{k}": 100 * pass_at_k(rs, k) for k in ks}, "paper_pass@16": paper})
    return out


def compare_runs(a: list[dict], b: list[dict], tau: float = DEFAULT_TAU, boot: int = 10000) -> dict:
    shared = {r["problem_id"] for r in a} & {r["problem_id"] for r in b}
    a = [r for r in a if r["problem_id"] in shared]
    b = [r for r in b if r["problem_id"] in shared]
    ga, gb = aggregate(a, tau), aggregate(b, tau)
    out = {m: dict(zip(("diff", "lo", "hi"), paired_bootstrap(ga, gb, m, boot), strict=True))
           for m in ("avg@k", "loop_rate", "trunc_rate", "mean_tokens")}
    la = [r["n_tokens"] for r in a]
    lb = [r["n_tokens"] for r in b]
    ks = stats.ks_2samp(la, lb)
    out["n_shared_problems"] = len(shared)
    out["length_ks"] = {"statistic": float(ks.statistic), "pvalue": float(ks.pvalue),
                        "median_a": float(np.median(la)), "median_b": float(np.median(lb))}
    return out


def first_divergence(a: list[int], b: list[int]) -> dict:
    n = min(len(a), len(b))
    idx = next((i for i in range(n) if a[i] != b[i]), None)
    if idx is None:
        return {"identical_prefix": True, "index": None, "relative": None, "len_a": len(a), "len_b": len(b)}
    return {"identical_prefix": False, "index": idx, "relative": idx / n, "len_a": len(a), "len_b": len(b)}
