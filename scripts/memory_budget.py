import json
from pathlib import Path

KV_PER_TOKEN = 2 * 26 * 8 * 128 * 2
LIMIT_GB = 8.5

tp = json.loads(Path("results/phase0/throughput.json").read_text())
rows = []
for repo, v in tp.items():
    quant = repo.rsplit("-", 1)[-1]
    weights = v["rows"][0]["peak_memory_gb"]
    free = LIMIT_GB - weights
    rows.append({
        "quant": quant,
        "weights_gb": weights,
        "kv_gb_per_1k_tokens": KV_PER_TOKEN * 1000 / 1e9,
        "max_single_session_tokens": int(free * 1e9 / KV_PER_TOKEN),
        "sessions_at_8k": int(free * 1e9 / (KV_PER_TOKEN * 8192)),
        "sessions_at_16k": int(free * 1e9 / (KV_PER_TOKEN * 16384)),
    })
out = {"kv_bytes_per_token": KV_PER_TOKEN, "limit_gb": LIMIT_GB, "rows": rows}
Path("results/phase3").mkdir(parents=True, exist_ok=True)
Path("results/phase3/memory_budget.json").write_text(json.dumps(out, indent=1))
for r in rows:
    print(r)
