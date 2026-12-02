
from __future__ import annotations

import json

import pytest

from overthink.eval.backends import GenResult, Job, Sampling
from overthink.eval.data import Problem
from overthink.eval.runner import RunConfig, load_done, pending_jobs, run

VOCAB = {34: "[THINK]", 35: "[/THINK]", 2: "</s>", 10: "hmm ", 11: r"so \boxed{4}", 12: r"\boxed{5}", 13: "x"}


def decode_keep(ids): return "".join(VOCAB[i] for i in ids)


def decode_answer(ids): return "".join("" if i in (34, 35, 2) else VOCAB[i] for i in ids)


class FakeBackend:

    def __init__(self, die_after: int | None = None):
        self.die_after, self.calls = die_after, []

    def stream(self, jobs, sampling):
        self.calls.append([j.key for j in jobs])
        for n, j in enumerate(jobs):
            if self.die_after is not None and n >= self.die_after:
                raise KeyboardInterrupt("simulated kill")
            ans = 11 if j.key[1] % 2 == 0 else 12
            yield GenResult(j.key, [34, 10, 35, ans], "stop", 1.0)


def problems(n=3):
    return [Problem(f"m{i}", "math500", "q", "4", {"level": str(i)}) for i in range(n)] + [
        Problem("a1", "aime2024", "q", "4")
    ]


def cfg(tmp_path, k=2):
    return RunConfig("t", "fake", "none", k, Sampling(max_tokens=10), out_root=tmp_path, progress_seconds=1e9)


def run_it(tmp_path, backend, k=2):
    return run(cfg(tmp_path, k), problems(), backend, lambda p: [1, 2], decode_keep, decode_answer, log=lambda s: None)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_full_run_writes_every_sample_once(tmp_path):
    p = run_it(tmp_path, FakeBackend())
    rs = rows(p)
    assert len(rs) == 8
    assert len({(r["problem_id"], r["sample_idx"]) for r in rs}) == 8


def test_row_fields_and_scoring(tmp_path):
    rs = rows(run_it(tmp_path, FakeBackend()))
    r = next(r for r in rs if r["problem_id"] == "m0" and r["sample_idx"] == 0)
    assert r["closed"] and r["boxed"] == "4" and r["correct"] is True
    assert r["output_text"] == r"[THINK]hmm [/THINK]so \boxed{4}"
    assert r["finish_reason"] == "stop" and r["n_tokens"] == 4 and r["model"] == "fake"
    r1 = next(r for r in rs if r["problem_id"] == "m0" and r["sample_idx"] == 1)
    assert r1["boxed"] == "5" and r1["correct"] is False
    for key in ["seed", "sampling", "git_sha", "quant", "rep32", "seconds", "prompt", "gold"]:
        assert key in r


def test_kill_then_resume_matches_uninterrupted(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run_it(tmp_path / "a", FakeBackend(die_after=3))
    partial = rows(tmp_path / "a" / "t" / "samples.jsonl")
    assert len(partial) == 3
    b2 = FakeBackend()
    p = run_it(tmp_path / "a", b2)
    assert len(b2.calls[0]) == 5
    clean = rows(run_it(tmp_path / "b", FakeBackend()))
    key = lambda r: (r["problem_id"], r["sample_idx"], r["correct"], r["n_tokens"])
    assert sorted(map(key, rows(p))) == sorted(map(key, clean))
    assert len(rows(p)) == 8


def test_truncated_last_line_is_repaired_and_redone(tmp_path):
    p = run_it(tmp_path, FakeBackend())
    lines = p.read_text().splitlines(keepends=True)
    p.write_text("".join(lines[:5]) + lines[5][: len(lines[5]) // 2])
    done, n = load_done(p)
    assert n == 5 and len(done) == 5
    assert p.read_text().endswith("\n")
    b = FakeBackend()
    run_it(tmp_path, b)
    assert len(b.calls[0]) == 3
    assert len(rows(p)) == 8


def test_finished_run_does_nothing_on_restart(tmp_path):
    run_it(tmp_path, FakeBackend())
    b = FakeBackend()
    run_it(tmp_path, b)
    assert b.calls == []


def test_longest_expected_problems_come_first():
    jobs = pending_jobs(problems(), 2, set(), lambda p: [1])
    order = [j.key[0] for _, j in jobs]
    assert order[:2] == ["a1", "a1"]
    assert order[2:4] == ["m2", "m2"]


def test_heartbeat_written(tmp_path):
    run_it(tmp_path, FakeBackend())
    hb = json.loads((tmp_path / "t" / "heartbeat").read_text())
    assert hb["done"] == hb["total"] == 8 and hb["eta_seconds"] == 0


def test_resume_uses_different_seed(tmp_path):
    seeds = []

    class B(FakeBackend):
        def stream(self, jobs, sampling):
            seeds.append(sampling.seed)
            return super().stream(jobs, sampling)

    with pytest.raises(KeyboardInterrupt):
        run_it(tmp_path, B(die_after=2))
    run_it(tmp_path, B())
    assert seeds[0] == 0 and seeds[1] == 2


def test_job_type_is_hashable_key():
    assert Job(("a", 0), [1]).key == ("a", 0)
