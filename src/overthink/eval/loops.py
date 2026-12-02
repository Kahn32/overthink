
from __future__ import annotations

import numpy as np

_BASE = np.uint64(1099511628211)


def window_hashes(ids: np.ndarray, n: int) -> np.ndarray:
    x = ids.astype(np.uint64) + np.uint64(1)
    w = len(x) - n + 1
    h = np.zeros(w, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            h = h * _BASE + x[k : k + w]
    return h


def rep_n(ids: np.ndarray | list[int], n: int = 32) -> float:
    a = np.asarray(ids)
    w = len(a) - n + 1
    if w <= 0:
        return 0.0
    h = window_hashes(a, n)
    return float((w - len(np.unique(h))) / w)


def rep_n_naive(ids: list[int], n: int = 32) -> float:
    seen: set[tuple[int, ...]] = set()
    dup = 0
    w = len(ids) - n + 1
    if w <= 0:
        return 0.0
    for i in range(w):
        t = tuple(ids[i : i + n])
        dup += t in seen
        seen.add(t)
    return dup / w
