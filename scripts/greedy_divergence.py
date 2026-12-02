
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from overthink.analysis.rq import first_divergence
from overthink.eval.backends import Job, MlxBackend, Sampling
from overthink.eval.data import math500_subset
from overthink.eval.prompts import build_prompt_ids

BASE = "mlx-community/Ministral-3-3B-Reasoning-2512-"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cap", type=int, default=3000)
    ap.add_argument("--a", default="4bit")
    ap.add_argument("--b", default="8bit")
    a = ap.parse_args()
    problems = sorted(random.Random(1).sample(sorted(math500_subset(), key=lambda p: p.id), a.n), key=lambda p: p.id)
    out: dict[str, dict[str, list[int]]] = {}
    for q in (a.a, a.b):
        be = MlxBackend(BASE + q, batch_size=1)
        jobs = [Job((p.id, 0), build_prompt_ids(be.tokenizer, p.question)) for p in problems]
        res = be.generate(jobs, Sampling(temperature=0.0, top_p=1.0, max_tokens=a.cap, seed=0))
        out[q] = {r.key[0]: r.ids for r in res}
        del be
    rows = []
    for p in problems:
        d = first_divergence(out[a.a][p.id], out[a.b][p.id])
        rows.append({"problem_id": p.id, **d})
    dest = Path("results/phase3/greedy_divergence.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"a": a.a, "b": a.b, "cap": a.cap, "rows": rows}, indent=1))
    ids = Path("results/phase3/greedy_ids.json")
    ids.write_text(json.dumps(out))
    rel = [r["relative"] for r in rows if r["relative"] is not None]
    print(f"{len(rows)} problems; identical prefixes: {sum(r['identical_prefix'] for r in rows)}; "
          f"median relative divergence point: {sorted(rel)[len(rel) // 2] if rel else None}")


if __name__ == "__main__":
    main()
