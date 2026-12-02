
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import comb

import numpy as np

DEFAULT_TAU = 0.3


def is_loop(row: dict, tau: float = DEFAULT_TAU) -> bool:
    truncated = row["finish_reason"] == "length"
    return row["rep32"] > tau or (truncated and not row["closed"])


@dataclass
class Agg:

    ids: list[str]
    n: np.ndarray
    correct: np.ndarray
    tokens: np.ndarray
    seconds: np.ndarray
    loops: np.ndarray
    trunc: np.ndarray


def aggregate(rows: Iterable[dict], tau: float = DEFAULT_TAU) -> Agg:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[str(r["problem_id"])].append(r)
    ids = sorted(by)
    col = lambda f: np.array([sum(f(r) for r in by[i]) for i in ids], dtype=float)
    return Agg(
        ids,
        np.array([len(by[i]) for i in ids], dtype=float),
        col(lambda r: float(r["correct"])),
        col(lambda r: r["n_tokens"]),
        col(lambda r: r["seconds"]),
        col(lambda r: float(is_loop(r, tau))),
        col(lambda r: float(r["finish_reason"] == "length")),
    )


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    if n < k:
        return float("nan")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_at_k(rows: Iterable[dict], k: int) -> float:
    by: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by[str(r["problem_id"])].append(bool(r["correct"]))
    vals = [pass_at_k_unbiased(len(v), sum(v), k) for v in by.values()]
    return float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float("nan")



def _ratio(num: np.ndarray, den: np.ndarray) -> float:
    return float(num.sum() / den.sum()) if den.sum() > 0 else float("inf")


METRICS = {
    "avg@k": lambda a: float(np.mean(a.correct / a.n)),
    "TPC": lambda a: _ratio(a.tokens, a.correct),
    "SPC": lambda a: _ratio(a.seconds, a.correct),
    "loop_rate": lambda a: float(a.loops.sum() / a.n.sum()),
    "trunc_rate": lambda a: float(a.trunc.sum() / a.n.sum()),
    "mean_tokens": lambda a: float(a.tokens.sum() / a.n.sum()),
}


def _take(a: Agg, idx: np.ndarray) -> Agg:
    return Agg(
        [], a.n[idx], a.correct[idx], a.tokens[idx], a.seconds[idx], a.loops[idx], a.trunc[idx]
    )


def bootstrap(a: Agg, metric: str, b: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    f = METRICS[metric]
    rng = np.random.default_rng(seed)
    p = len(a.ids) or len(a.n)
    draws = np.array([f(_take(a, rng.integers(0, p, p))) for _ in range(b)])
    lo, hi = np.nanpercentile(draws[np.isfinite(draws)], [2.5, 97.5]) if np.isfinite(draws).any() else (np.nan, np.nan)
    return f(a), float(lo), float(hi)


def paired_bootstrap(
    a: Agg, b_: Agg, metric: str, b: int = 10000, seed: int = 0
) -> tuple[float, float, float]:
    shared = sorted(set(a.ids) & set(b_.ids))
    ia = np.array([a.ids.index(i) for i in shared])
    ib = np.array([b_.ids.index(i) for i in shared])
    f = METRICS[metric]
    rng = np.random.default_rng(seed)
    p = len(shared)
    diffs = []
    for _ in range(b):
        s = rng.integers(0, p, p)
        diffs.append(f(_take(b_, ib[s])) - f(_take(a, ia[s])))
    d = np.array(diffs)
    d = d[np.isfinite(d)]
    est = f(_take(b_, ib)) - f(_take(a, ia))
    lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
    return float(est), float(lo), float(hi)


def summarize(rows: list[dict], tau: float = DEFAULT_TAU, ks: tuple[int, ...] = (1, 4),
              b: int = 10000, seed: int = 0) -> dict:
    a = aggregate(rows, tau)
    out: dict = {"n_problems": len(a.ids), "n_samples": int(a.n.sum())}
    for m in METRICS:
        est, lo, hi = bootstrap(a, m, b, seed)
        out[m] = {"est": est, "lo": lo, "hi": hi}
    toks = np.array([r["n_tokens"] for r in rows], dtype=float)
    out["median_tokens"] = float(np.median(toks)) if len(toks) else float("nan")
    for k in ks:
        out[f"pass@{k}"] = pass_at_k(rows, k)
    return out
