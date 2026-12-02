
from __future__ import annotations

import random
from collections import defaultdict

from overthink.eval.metrics import is_loop


def eligible(row: dict, tau: float, max_tokens: int | None = None) -> bool:
    ok = bool(row["correct"]) and bool(row["closed"]) and not is_loop(row, tau)
    return ok and (max_tokens is None or row["n_tokens"] <= max_tokens)


def select(rows: list[dict], tau: float = 0.3, seed: int = 0, max_tokens: int | None = None) -> dict:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["problem_id"]].append(r)
    rng = random.Random(seed)
    short, rand, dropped = [], [], []
    for pid in sorted(by):
        ok = [r for r in by[pid] if eligible(r, tau, max_tokens)]
        if not ok:
            dropped.append(pid)
            continue
        short.append(min(ok, key=lambda r: (r["n_tokens"], r["sample_idx"])))
        rand.append(rng.choice(sorted(ok, key=lambda r: r["sample_idx"])))
    correct = [r for r in rows if eligible(r, tau, max_tokens)]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    stats = {
        "problems": len(by), "kept": len(short), "dropped": len(dropped),
        "mean_tokens_all_eligible": mean([r["n_tokens"] for r in correct]),
        "mean_tokens_short": mean([r["n_tokens"] for r in short]),
        "mean_tokens_rand": mean([r["n_tokens"] for r in rand]),
    }
    stats["mean_length_reduction_short_vs_rand"] = (
        1 - stats["mean_tokens_short"] / stats["mean_tokens_rand"] if short else float("nan")
    )
    return {"short": short, "rand": rand, "dropped": dropped, "stats": stats}
