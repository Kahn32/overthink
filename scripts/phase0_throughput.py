
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
from huggingface_hub import hf_hub_download
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler

N_TOKENS = 2000
BATCH_SIZES = [1, 2, 4, 8]
CHECKPOINTS = [500, 1000, 1500, 2000]
PROBLEM = (
    "Let N be the number of ordered triples (a, b, c) of positive integers with "
    "a + b + c = 60 and abc divisible by 60. Find N mod 1000. Put the final answer in \\boxed{}."
)


def system_message() -> dict:
    sp = Path(hf_hub_download("mistralai/Ministral-3-3B-Reasoning-2512", "SYSTEM_PROMPT.txt")).read_text()
    a, b = sp.find("[THINK]"), sp.find("[/THINK]")
    return {
        "role": "system",
        "content": [
            {"type": "text", "text": sp[:a]},
            {"type": "thinking", "thinking": sp[a + 7 : b], "closed": True},
            {"type": "text", "text": sp[b + 8 :]},
        ],
    }


def run(model, prompt_ids: list[int], batch: int) -> dict:
    mx.clear_cache()
    mx.reset_peak_memory()
    gen = BatchGenerator(
        model,
        max_tokens=N_TOKENS,
        stop_tokens=None,
        sampler=make_sampler(temp=0.7),
        completion_batch_size=batch,
        prefill_batch_size=batch,
    )
    gen.insert([prompt_ids] * batch, [N_TOKENS] * batch)
    counts = [0] * batch
    uid0 = None
    marks: dict[int, float] = {}
    t0 = time.perf_counter()
    first_token_t = None
    while responses := gen.next_generated():
        for r in responses:
            uid0 = r.uid if uid0 is None else uid0
            if first_token_t is None:
                first_token_t = time.perf_counter()
            counts[r.uid - uid0] += 1
        steps = min(counts)
        for c in CHECKPOINTS:
            if steps >= c and c not in marks:
                marks[c] = time.perf_counter() - first_token_t
    total = time.perf_counter() - t0
    gen.close()
    decode_secs = total - (first_token_t - t0)
    total_tokens = sum(counts)

    prev_c, prev_t, intervals = 0, 0.0, {}
    for c in CHECKPOINTS:
        if c in marks:
            intervals[f"{prev_c}-{c}"] = round(batch * (c - prev_c) / (marks[c] - prev_t), 2)
            prev_c, prev_t = c, marks[c]
    return {
        "batch": batch,
        "tokens_per_seq": counts,
        "prefill_plus_first_token_s": round(first_token_t - t0, 2),
        "decode_s": round(decode_secs, 2),
        "aggregate_tok_s": round(total_tokens / decode_secs, 2),
        "per_seq_tok_s": round(total_tokens / decode_secs / batch, 2),
        "interval_aggregate_tok_s": intervals,
        "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
    }


def main() -> None:
    repo = sys.argv[1]
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "results/phase0/throughput.json")
    model, tok = load(repo)
    msgs = [system_message(), {"role": "user", "content": PROBLEM}]
    prompt_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    existing = json.loads(out.read_text()) if out.exists() else {}
    rows = []
    for b in BATCH_SIZES:
        row = run(model, prompt_ids, b)
        print(repo, row, flush=True)
        rows.append(row)
    batt = subprocess.run(["pmset", "-g", "batt"], check=False, capture_output=True, text=True).stdout
    low = re.search(r"lowpowermode\s+(\d)", subprocess.run(["pmset", "-g"], check=False, capture_output=True, text=True).stdout)
    existing[repo] = {
        "n_tokens": N_TOKENS,
        "prompt_tokens": len(prompt_ids),
        "power": {"ac": "AC Power" in batt, "low_power_mode": bool(int(low.group(1))) if low else None},
        "rows": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(existing, indent=2))


if __name__ == "__main__":
    main()
