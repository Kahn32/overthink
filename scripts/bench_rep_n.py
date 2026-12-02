
import json
import time
from pathlib import Path

import numpy as np

from overthink.eval.loops import rep_n

rng = np.random.default_rng(0)
seqs = []
for i in range(1000):
    s = rng.integers(0, 131072, size=16384)
    if i % 4 == 0:
        block = s[8000:8200].copy()
        s[8200:16384] = np.resize(block, 16384 - 8200)
    seqs.append(s)
t = time.perf_counter()
vals = [rep_n(s, 32) for s in seqs]
secs = time.perf_counter() - t
out = {"sequences": 1000, "length": 16384, "n": 32, "total_seconds": round(secs, 3),
       "ms_per_sequence": round(1000 * secs / 1000, 3),
       "mean_rep_n_clean": float(np.mean([v for i, v in enumerate(vals) if i % 4])),
       "mean_rep_n_looped": float(np.mean([v for i, v in enumerate(vals) if i % 4 == 0]))}
Path("results/phase2").mkdir(parents=True, exist_ok=True)
Path("results/phase2/rep_n_bench.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
