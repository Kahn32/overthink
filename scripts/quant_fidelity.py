
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load

from overthink.eval.data import load_benchmark
from overthink.eval.prompts import build_prompt_ids

BASE = "mlx-community/Ministral-3-3B-Reasoning-2512-"
QUANTS = ["bf16", "8bit", "6bit", "4bit"]


def logprobs(model, ids: list[int], start: int) -> mx.array:
    out = model(mx.array([ids]))[0, start - 1 : len(ids) - 1].astype(mx.float32)
    return out - mx.logsumexp(out, axis=-1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", type=Path, nargs="+")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--len", type=int, default=1536)
    ap.add_argument("--out", type=Path, default=Path("results/phase7/fidelity.json"))
    a = ap.parse_args()
    rows = [json.loads(line) for p in a.samples for line in p.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r["n_tokens"] >= a.len and r["quant"] == "4bit" and r.get("closed") is not None]
    rows = sorted(rows, key=lambda r: (r["source"], r["problem_id"]))[:: max(1, len(rows) // a.n)][: a.n]
    questions = {}
    for b in ("math500_subset", "amc23", "aime"):
        questions.update({p.id: p.question for p in load_benchmark(b)[0]})
    _, tok = load(BASE + "4bit")
    seqs = []
    for r in rows:
        prompt = build_prompt_ids(tok, questions[r["problem_id"]])
        seqs.append((r["problem_id"], prompt + r["output_ids"][: a.len], len(prompt)))
    tmp = Path(tempfile.mkdtemp(prefix="fidelity_"))
    result: dict = {"n_sequences": len(seqs), "tokens_per_sequence": a.len, "per_quant": {}}
    try:
        for q in QUANTS:
            model, _ = load(BASE + q)
            per_seq = []
            for k, (pid, ids, start) in enumerate(seqs):
                lp = logprobs(model, ids, start)
                mx.eval(lp)
                if q == "bf16":
                    np.save(tmp / f"{k}.npy", np.array(lp).astype(np.float16))
                    continue
                ref = mx.array(np.load(tmp / f"{k}.npy").astype(np.float32))
                p_ref = mx.exp(ref)
                kl = (p_ref * (ref - lp)).sum(-1)
                top1 = (ref.argmax(-1) == lp.argmax(-1)).astype(mx.float32)
                tgt = mx.array(ids[start:])
                dlp = mx.take_along_axis(lp, tgt[:, None], 1)[:, 0] - mx.take_along_axis(ref, tgt[:, None], 1)[:, 0]
                mx.eval(kl, top1, dlp)
                per_seq.append({"problem_id": pid, "kl": np.array(kl).tolist(), "top1": np.array(top1).tolist(),
                                "dlogp": np.array(dlp).tolist()})
            del model
            mx.clear_cache()
            if q != "bf16":
                result["per_quant"][q] = per_seq
                print(q, "mean KL", float(np.mean([np.mean(s["kl"]) for s in per_seq])),
                      "top1", float(np.mean([np.mean(s["top1"]) for s in per_seq])), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
