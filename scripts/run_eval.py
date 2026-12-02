
from __future__ import annotations

import argparse
import os
import tomllib
from pathlib import Path

from overthink.eval.backends import MlxBackend, Sampling, kv_bytes_per_token, max_safe_batch
from overthink.eval.data import load_benchmark, take
from overthink.eval.prompts import build_prompt_ids, system_prompt_sha256
from overthink.eval.runner import RunConfig, run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    c = tomllib.loads(a.config.read_text())
    limit = a.limit or c.get("limit")
    sampling = Sampling(c["temperature"], c["top_p"], c["max_tokens"], c.get("seed", 0))

    from huggingface_hub import snapshot_download

    model_dir = Path(snapshot_download(c["model"], allow_patterns=["config.json"]))
    kv = kv_bytes_per_token(model_dir / "config.json")
    weights_gb = {"4bit": 2.8, "5bit": 3.2, "6bit": 3.7, "8bit": 4.5, "bf16": 7.8}[c["quant"]]
    safe = max_safe_batch(kv, c["max_tokens"], 400, weights_gb)
    want = int(os.environ.get("OVERTHINK_BATCH", c.get("batch_size", 4))) or safe
    batch = min(want, safe)
    print(f"KV {kv} bytes/token; safe batch at cap {c['max_tokens']}: {safe}; using {batch}")

    backend = MlxBackend(c["model"], batch_size=batch, entropy=c.get("entropy", False), adapter_path=c.get("adapter"))
    tok = backend.tokenizer
    if "controller" in c:
        from overthink.controllers.build import processors_for

        backend.processors_for = processors_for(c["controller"], tok, c.get("cue", "boxed"))
    inner = tok._tokenizer
    keep = lambda ids: inner.decode(ids, skip_special_tokens=False)
    skip = lambda ids: inner.decode(ids, skip_special_tokens=True)
    for bench in c["benchmarks"]:
        problems, info = load_benchmark(bench)
        n = c.get("limits", {}).get(bench, limit)
        if n and n < len(problems):
            problems = take(problems, n)
        cfg = RunConfig(
            name=f"{c['name']}__{bench}", model=c["model"], quant=c["quant"], k=c["k"], sampling=sampling,
            tau=c.get("tau", 0.3), require_think=c.get("think", True),
            meta={"benchmark": bench, "dataset": info, "system_prompt_sha256": system_prompt_sha256(),
                  "batch_size": batch, "limit": limit, "adapter": c.get("adapter"), "controller": c.get("controller"), "cue": c.get("cue"), "entropy": c.get("entropy", False)},
        )
        run(cfg, problems, backend, lambda p: build_prompt_ids(tok, p.question, c.get("system_prompt", True)), keep, skip)


if __name__ == "__main__":
    main()
