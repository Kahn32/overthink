
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LABELS = Path("data/loop_labels.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tail", type=int, default=1500, help="characters of output tail to show")
    a = ap.parse_args()
    rows = []
    for d in a.runs:
        for line in (d / "samples.jsonl").read_text().splitlines():
            r = json.loads(line)
            rows.append({"run": d.name, "problem_id": r["problem_id"], "sample_idx": r["sample_idx"],
                         "text": r["output_text"], "closed": r["closed"], "n_tokens": r["n_tokens"]})
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    rows = rows[: a.n]
    done = set()
    if LABELS.exists():
        done = {(x["run"], x["problem_id"], x["sample_idx"]) for x in map(json.loads, LABELS.read_text().splitlines())}
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows, 1):
        key = (r["run"], r["problem_id"], r["sample_idx"])
        if key in done:
            continue
        print("\n" + "=" * 80)
        print(f"[{i}/{len(rows)}] {r['n_tokens']} tokens, think block {'closed' if r['closed'] else 'NOT closed'}")
        print("..." + r["text"][-a.tail :])
        while (k := input("\nloop? [y/n/s/q] ").strip().lower()) not in {"y", "n", "s", "q"}:
            pass
        if k == "q":
            break
        if k == "s":
            continue
        with LABELS.open("a") as f:
            f.write(json.dumps({"run": r["run"], "problem_id": r["problem_id"], "sample_idx": r["sample_idx"], "loop": k == "y"}) + "\n")


if __name__ == "__main__":
    main()
