
from __future__ import annotations

import json
import os
import time
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

LOGITS_PROCESSOR = Callable


@dataclass(frozen=True)
class Job:
    key: tuple[str, int]
    prompt_ids: list[int]


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int = 8192
    seed: int = 0


@dataclass
class GenResult:
    key: tuple[str, int]
    ids: list[int]
    finish_reason: str
    seconds: float
    entropy_blocks: list[float] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


class Backend(Protocol):
    name: str

    def generate(self, jobs: list[Job], sampling: Sampling) -> list[GenResult]: ...


def kv_bytes_per_token(config_json: Path, dtype_bytes: int = 2) -> int:
    c = json.loads(config_json.read_text())
    t = c.get("text_config", c)
    head_dim = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
    return 2 * t["num_hidden_layers"] * t["num_key_value_heads"] * head_dim * dtype_bytes


def max_safe_batch(kv_per_token: int, max_tokens: int, prompt_tokens: int, weights_gb: float,
                   limit_gb: float = 8.5, hard_max: int = 8) -> int:
    per_seq = kv_per_token * (max_tokens + prompt_tokens) / 1e9
    return max(1, min(hard_max, int((limit_gb - weights_gb) // per_seq)))


class MlxBackend:

    def __init__(self, repo: str, batch_size: int = 4, entropy: bool = False,
                 processors_for: Callable[[Job], list[LOGITS_PROCESSOR]] | None = None,
                 adapter_path: str | None = None):
        from mlx_lm import load

        self.name = f"mlx:{repo}" + (f"+{adapter_path}" if adapter_path else "")
        self.repo = repo
        self.model, self.tokenizer = load(repo, adapter_path=adapter_path)
        self.batch_size = batch_size
        self.entropy = entropy
        self.processors_for = processors_for

    def generate(self, jobs: list[Job], sampling: Sampling) -> list[GenResult]:
        return list(self.stream(jobs, sampling))

    def stream(self, jobs: list[Job], sampling: Sampling) -> Iterator[GenResult]:
        import mlx.core as mx
        from mlx_lm.generate import BatchGenerator
        from mlx_lm.sample_utils import make_sampler

        if not jobs:
            return
        mx.random.seed(sampling.seed)
        mx.set_cache_limit(1 << 30)
        top_p = 0.0 if sampling.top_p >= 1.0 else sampling.top_p
        eos = sorted(self.tokenizer.eos_token_ids)
        gen = BatchGenerator(
            self.model,
            stop_tokens=[[t] for t in eos],
            sampler=make_sampler(temp=sampling.temperature, top_p=top_p),
            completion_batch_size=self.batch_size,
            prefill_batch_size=min(self.batch_size, 4),
        )
        procs = [self.processors_for(j) for j in jobs] if self.processors_for else None
        uids = gen.insert([j.prompt_ids for j in jobs], [sampling.max_tokens] * len(jobs),
                          logits_processors=procs)
        by_uid = dict(zip(uids, jobs, strict=True))
        procs_by_uid = dict(zip(uids, procs or [[] for _ in jobs], strict=True))
        toks: dict[int, list[int]] = {u: [] for u in uids}
        secs: dict[int, float] = {u: 0.0 for u in uids}
        ent_acc: dict[int, object] = {}
        ent_n: dict[int, int] = {u: 0 for u in uids}
        ent_blocks: dict[int, list[float]] = {u: [] for u in uids}
        t_prev = time.perf_counter()
        try:
            while responses := gen.next_generated():
                now = time.perf_counter()
                share = (now - t_prev) / len(responses)
                t_prev = now
                for r in responses:
                    u = r.uid
                    secs[u] += share
                    if r.finish_reason != "stop":
                        toks[u].append(int(r.token))
                    if self.entropy:
                        e = -(mx.exp(r.logprobs) * r.logprobs).sum()
                        ent_acc[u] = e if u not in ent_acc else ent_acc[u] + e
                        ent_n[u] += 1
                        if ent_n[u] % 64 == 0:
                            ent_blocks[u].append(float(ent_acc.pop(u)) / 64)
                    if r.finish_reason is not None:
                        events = [e for p in procs_by_uid.pop(u) for e in getattr(p, "events", [])]
                        yield GenResult(by_uid[u].key, toks.pop(u), r.finish_reason, secs.pop(u),
                                        ent_blocks.pop(u), {"controller_events": events} if events else {})
        finally:
            gen.close()


class BudgetError(RuntimeError):
    pass


class MistralApiBackend:

    def __init__(self, model: str, usd_per_m_in: float, usd_per_m_out: float, cap_usd: float,
                 confirmed: bool = False):
        if cap_usd <= 0 or not confirmed:
            raise BudgetError("paid API use needs a positive cap in configs/budget.yaml and explicit confirmation")
        self.name, self.model, self.cap = f"mistral_api:{model}", model, cap_usd
        self.rate_in, self.rate_out, self.spent = usd_per_m_in, usd_per_m_out, 0.0

    def generate(self, jobs: list[Job], sampling: Sampling) -> list[GenResult]:
        raise NotImplementedError("API jobs carry text prompts, not ids; implemented when R6 is approved")

    def _post(self, messages: list[dict], sampling: Sampling) -> dict:
        key = os.environ["MISTRAL_API_KEY"]
        body = json.dumps({"model": self.model, "messages": messages, "temperature": sampling.temperature,
                           "top_p": sampling.top_p, "max_tokens": sampling.max_tokens}).encode()
        req = urllib.request.Request("https://api.mistral.ai/v1/chat/completions", body,
                                     {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.load(r)
        u = out["usage"]
        self.spent += (u["prompt_tokens"] * self.rate_in + u["completion_tokens"] * self.rate_out) / 1e6
        if self.spent > self.cap:
            raise BudgetError(f"spent {self.spent:.4f} USD exceeds cap {self.cap}")
        return out
