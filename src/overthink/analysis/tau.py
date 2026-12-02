
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_labels(path: Path = Path("data/loop_labels.jsonl")) -> dict[tuple[str, str, int], bool]:
    out = {}
    for line in path.read_text().splitlines():
        x = json.loads(line)
        out[(x["run"], x["problem_id"], x["sample_idx"])] = bool(x["loop"])
    return out


def prf(pred: np.ndarray, truth: np.ndarray) -> dict:
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if not (np.isnan(p) or np.isnan(r)) and p + r else float("nan")
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def calibrate(rows: list[dict], truth: list[bool], grid: np.ndarray | None = None) -> dict:
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2) if grid is None else grid
    y = np.array(truth, dtype=bool)
    rep = np.array([r["rep32"] for r in rows])
    trunc_open = np.array([r["finish_reason"] == "length" and not r["closed"] for r in rows])
    table = []
    for t in grid:
        table.append({"tau": float(t), "rep32_only": prf(rep > t, y), "full": prf((rep > t) | trunc_open, y)})
    best = max(table, key=lambda x: (np.nan_to_num(x["full"]["f1"], nan=-1), x["tau"]))
    return {"n": len(rows), "n_loops": int(y.sum()), "table": table, "best_tau": best["tau"], "best": best["full"]}
