
from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from overthink.eval.backends import GenResult, Job, Sampling
from overthink.eval.data import Problem, expected_length_rank
from overthink.eval.loops import rep_n
from overthink.eval.parse import parse_ids, score_parsed


@dataclass
class RunConfig:
    name: str
    model: str
    quant: str
    k: int
    sampling: Sampling
    out_root: Path = Path("results")
    tau: float = 0.3
    progress_seconds: float = 300.0
    require_think: bool = True
    meta: dict = field(default_factory=dict)

    @property
    def out_dir(self) -> Path:
        return self.out_root / self.name

    @property
    def samples_path(self) -> Path:
        return self.out_dir / "samples.jsonl"


def git_state() -> dict:
    def sh(*a: str) -> str:
        return subprocess.run(["git", *a], capture_output=True, text=True, check=False).stdout.strip()

    return {"git_sha": sh("rev-parse", "HEAD") or None, "git_dirty": bool(sh("status", "--porcelain"))}


def load_done(path: Path) -> tuple[set[tuple[str, int]], int]:
    if not path.exists():
        return set(), 0
    good, keep_bytes = set(), 0
    with path.open("rb") as f:
        for raw in f:
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                break
            good.add((row["problem_id"], row["sample_idx"]))
            keep_bytes += len(raw)
    if keep_bytes != path.stat().st_size:
        with path.open("r+b") as f:
            f.truncate(keep_bytes)
    return good, len(good)


def pending_jobs(problems: Iterable[Problem], k: int, done: set[tuple[str, int]],
                 build_prompt: Callable[[Problem], list[int]]) -> list[tuple[Problem, Job]]:
    ordered = sorted(problems, key=lambda p: (-expected_length_rank(p), p.id))
    out = []
    for p in ordered:
        todo = [j for j in range(k) if (p.id, j) not in done]
        if todo:
            ids = build_prompt(p)
            out += [(p, Job((p.id, j), ids)) for j in todo]
    return out


def make_row(cfg: RunConfig, p: Problem, job: Job, res: GenResult, decode_keep: Callable,
             decode_answer: Callable, seed: int, git: dict) -> dict:
    parsed = parse_ids(res.ids, decode_answer, cfg.require_think)
    n = len(res.ids)
    return {
        "problem_id": p.id, "sample_idx": job.key[1], "source": p.source,
        "prompt": p.question, "prompt_tokens": len(job.prompt_ids),
        "output_text": decode_keep(res.ids), "output_ids": res.ids,
        "n_tokens": n, "finish_reason": res.finish_reason,
        "seconds": res.seconds, "tok_s": n / res.seconds if res.seconds > 0 else None,
        "closed": parsed.closed, "boxed": parsed.boxed, "boxed_in_think": parsed.boxed_in_think,
        "gold": p.gold, "correct": score_parsed(parsed, p.gold),
        "rep32": rep_n(res.ids, 32), "entropy_blocks": res.entropy_blocks or None,
        "extra": res.extra or None,
        "model": cfg.model, "quant": cfg.quant, "sampling": asdict(cfg.sampling), "seed": seed,
        **git,
    }


def run(cfg: RunConfig, problems: list[Problem], backend, build_prompt: Callable[[Problem], list[int]],
        decode_keep: Callable, decode_answer: Callable, log: Callable[[str], None] = print) -> Path:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "config.json").write_text(json.dumps(
        {"name": cfg.name, "model": cfg.model, "quant": cfg.quant, "k": cfg.k,
         "sampling": asdict(cfg.sampling), "tau": cfg.tau, "meta": cfg.meta}, indent=1, default=str))
    done, n_done0 = load_done(cfg.samples_path)
    jobs = pending_jobs(problems, cfg.k, done, build_prompt)
    total = len(problems) * cfg.k
    log(f"[{cfg.name}] {n_done0}/{total} already done, {len(jobs)} to run")
    if not jobs:
        return cfg.samples_path
    by_key = {j.key: (p, j) for p, j in jobs}

    sampling = Sampling(**{**asdict(cfg.sampling), "seed": cfg.sampling.seed + n_done0})
    git = git_state()
    stream = backend.stream(
        [j for _, j in jobs], sampling) if hasattr(backend, "stream") else iter(backend.generate([j for _, j in jobs], sampling))
    t0 = last_progress = time.time()
    finished = 0
    with cfg.samples_path.open("a") as f:
        for res in stream:
            p, job = by_key[res.key]
            row = make_row(cfg, p, job, res, decode_keep, decode_answer, sampling.seed, git)
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
            finished += 1
            now = time.time()
            eta = (now - t0) / finished * (len(jobs) - finished)
            hb = {"time": now, "done": n_done0 + finished, "total": total, "eta_seconds": round(eta)}
            (cfg.out_dir / "heartbeat").write_text(json.dumps(hb))
            if now - last_progress >= cfg.progress_seconds or finished == len(jobs):
                log(f"[{cfg.name}] {hb['done']}/{total} done, ETA {eta / 3600:.2f} h")
                last_progress = now
    return cfg.samples_path
