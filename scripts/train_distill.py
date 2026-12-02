from __future__ import annotations

import json
import os
from pathlib import Path

from mlx_lm.tokenizer_utils import load as load_tok

from overthink.analysis.rq import load_rows
from overthink.distill.dataset import PretokDataset
from overthink.distill.select import select
from overthink.distill.train import train_adapter
from overthink.eval.prompts import build_prompt_ids

MODEL = "mlx-community/Ministral-3-3B-Reasoning-2512-4bit"
MAX_SEQ = int(os.environ.get("OVERTHINK_MAXSEQ", 3300))
MAX_TRACE = MAX_SEQ - 400


def main() -> None:
    from huggingface_hub import snapshot_download

    tok = load_tok(Path(snapshot_download(MODEL, allow_patterns=["*.json", "*.jinja", "*.txt"])))
    traces = load_rows("results/pool_traces_4bit__train_pool")
    sel = select(traces, tau=0.3, seed=0, max_tokens=MAX_TRACE)
    dev_rows = load_rows("results/dev_base_4bit__dev_pool")
    dev_sel = select(dev_rows, tau=0.3, seed=0, max_tokens=MAX_TRACE)["short"]
    prompt = lambda r: build_prompt_ids(tok, r["prompt"])
    val = PretokDataset(dev_sel, prompt, MAX_SEQ)
    stats = {**sel["stats"], "max_trace_tokens": MAX_TRACE, "val_examples": len(val)}
    Path("results/phase5").mkdir(parents=True, exist_ok=True)
    out = {}
    for name in ("short", "rand"):
        ds = PretokDataset(sel[name], prompt, MAX_SEQ)
        stats[f"train_examples_{name}"] = len(ds)
        out[name] = train_adapter(MODEL, ds, val, Path(f"results/adapters/d_{name}"), rank=8, num_layers=16, lr=5e-5,
                                  iters=80, batch_size=1, max_seq_length=MAX_SEQ, grad_accumulation_steps=2,
                                  steps_per_eval=20, seed=0)
    Path("results/phase5/selection.json").write_text(json.dumps(stats, indent=1))
    Path("results/phase5/training.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
