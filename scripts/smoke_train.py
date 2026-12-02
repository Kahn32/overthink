import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from mlx_lm.tokenizer_utils import load as load_tok

from overthink.analysis.rq import load_rows
from overthink.distill.dataset import PretokDataset
from overthink.distill.select import select
from overthink.distill.train import train_adapter
from overthink.eval.prompts import build_prompt_ids

MODEL = "mlx-community/Ministral-3-3B-Reasoning-2512-4bit"
max_seq = int(sys.argv[1])
tok = load_tok(Path(snapshot_download(MODEL, allow_patterns=["*.json", "*.jinja", "*.txt"])))
rows = load_rows("results/dev_base_4bit__dev_pool")
sel = select(rows, max_tokens=max_seq - 400)["short"]
sel = sorted(sel, key=lambda r: -r["n_tokens"])[:6]
print("examples", len(sel), [r["n_tokens"] for r in sel])
prompt = lambda r: build_prompt_ids(tok, r["prompt"])
train, val = PretokDataset(sel[:4], prompt, max_seq), PretokDataset(sel[4:6], prompt, max_seq)
print(train_adapter(MODEL, train, val, Path("/tmp/smoke_adapter"), iters=4, batch_size=1, max_seq_length=max_seq,
                    grad_accumulation_steps=2, steps_per_eval=2))
