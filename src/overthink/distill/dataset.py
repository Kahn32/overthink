
from __future__ import annotations

from collections.abc import Callable

EOS = 2


class PretokDataset:
    def __init__(self, rows: list[dict], prompt_ids: Callable[[dict], list[int]], max_len: int | None = None):
        self._rows = []
        for r in rows:
            ids = list(r["output_ids"])
            if not ids or ids[0] != 34 or 35 not in ids:
                continue
            p = prompt_ids(r)
            if max_len is not None and len(p) + len(ids) + 1 > max_len:
                continue
            self._rows.append({"prompt": p, "output": ids})

    def process(self, d: dict) -> tuple[list[int], int]:
        return d["prompt"] + d["output"] + [EOS], len(d["prompt"])

    def __getitem__(self, i: int) -> dict:
        return self._rows[i]

    def __len__(self) -> int:
        return len(self._rows)
