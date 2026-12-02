from __future__ import annotations

import argparse
import json
import os
import tomllib
from pathlib import Path

from overthink.controllers.build import CUES, build_trigger
from overthink.controllers.replay import assemble, plan_replay
from overthink.eval.backends import Job, MlxBackend, Sampling
from overthink.eval.data import load_benchmark
from overthink.eval.prompts import build_prompt_ids
from overthink.eval.runner import RunConfig, git_state, load_done, make_row

BENCH = ["math500_subset", "amc23", "aime", "dev_pool"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    c = tomllib.loads(ap.parse_args().config.read_text())
    ctl = c["controller"]
    backend = MlxBackend(c["model"], batch_size=c.get("batch_size", 4))
    tok = backend.tokenizer
    inner = tok._tokenizer
    keep = lambda ids: inner.decode(ids, skip_special_tokens=False)
    skip = lambda ids: inner.decode(ids, skip_special_tokens=True)
    cue_ids = [int(t) for t in tok.encode(CUES[c.get("cue", "boxed")], add_special_tokens=False)]
    sampling = Sampling(c["temperature"], c["top_p"], c.get("answer_tokens", 64), c.get("seed", 0))
    git = git_state()
    for b in BENCH:
        src = Path("results") / f"{c['baseline']}__{b}" / "samples.jsonl"
        if not src.exists():
            continue
        rows = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
        rows = rows[: c.get("limit", len(rows))]
        problems = {p.id: p for p in load_benchmark(b)[0]}
        plan = plan_replay(rows, lambda: build_trigger(ctl), cue_ids)
        rc = RunConfig(f"{c['name']}__{b}", c["model"], c["quant"], 1, sampling,
                       meta={"baseline": c["baseline"], "controller": ctl, "cue": c.get("cue", "boxed"), "replay": True})
        rc.out_dir.mkdir(parents=True, exist_ok=True)
        (rc.out_dir / "config.json").write_text(json.dumps({"name": rc.name, "meta": rc.meta}, default=str))
        done, _ = load_done(rc.samples_path)
        todo = [(r, f) for r, f in plan if f is not None and (r["problem_id"], r["sample_idx"]) not in done]
        print(f"{rc.name}: {len(plan)} baseline samples, fires on {sum(f is not None for _, f in plan)}, generating {len(todo)}", flush=True)
        jobs = [Job((r["problem_id"], r["sample_idx"]),
                    build_prompt_ids(tok, problems[r["problem_id"]].question) + r["output_ids"][:f] + [35] + cue_ids)
                for r, f in todo]
        by_key = {(r["problem_id"], r["sample_idx"]): (r, f) for r, f in plan}
        with rc.samples_path.open("a") as out:
            def emit(row: dict) -> None:
                out.write(json.dumps(row) + "\n")
                out.flush()
                os.fsync(out.fileno())

            for r, f in plan:
                key = (r["problem_id"], r["sample_idx"])
                if f is None and key not in done:
                    emit({**r, "extra": {"replay": "unchanged"}})
            for res in backend.stream(jobs, sampling) if jobs else []:
                r, f = by_key[res.key]
                res.ids = assemble(r["output_ids"][:f], cue_ids, res.ids)
                res.seconds = r["seconds"] * f / max(1, r["n_tokens"]) + res.seconds
                res.entropy_blocks = (r.get("entropy_blocks") or [])[: f // 64]
                res.extra = {"replay": "fired", "fired_at": f, "baseline_tokens": r["n_tokens"], "controller": ctl["type"]}
                row = make_row(rc, problems[r["problem_id"]], Job(res.key, []), res, keep, skip, sampling.seed, git)
                row["prompt_tokens"] = r["prompt_tokens"]
                emit(row)


if __name__ == "__main__":
    main()
