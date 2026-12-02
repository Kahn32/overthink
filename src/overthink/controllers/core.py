
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from overthink.eval.loops import rep_n

THINK_OPEN = 34
THINK_CLOSE = 35
EOS = 2


class Trigger:

    name = "trigger"

    def check(self, think: list[int], entropy: list[float]) -> bool:
        raise NotImplementedError


@dataclass
class LoopExit(Trigger):

    n: int = 32
    window: int = 512
    every: int = 64
    tau: float = 0.3
    name: str = "loop"

    def check(self, think: list[int], entropy: list[float]) -> bool:
        if len(think) % self.every or len(think) < self.n * 2:
            return False
        return rep_n(think[-self.window :], self.n) > self.tau


@dataclass
class EntropyExit(Trigger):

    window: int = 256
    h: float = 0.3
    n: int = 32
    tau: float = 0.3
    every: int = 64
    name: str = "entropy"

    def check(self, think: list[int], entropy: list[float]) -> bool:
        if len(think) % self.every or len(entropy) < self.window:
            return False
        if float(np.mean(entropy[-self.window :])) >= self.h:
            return False
        return rep_n(think[-self.window :], self.n) > self.tau / 2


@dataclass
class ThinkBudget(Trigger):

    budget: int = 2048
    name: str = "budget"

    def check(self, think: list[int], entropy: list[float]) -> bool:
        return len(think) >= self.budget


@dataclass
class Combined(Trigger):

    triggers: list[Trigger] = field(default_factory=list)
    name: str = "combined"

    def check(self, think: list[int], entropy: list[float]) -> bool:
        return any(t.check(think, entropy) for t in self.triggers)


@dataclass
class ExitController:

    trigger: Trigger
    cue_ids: list[int]
    answer_budget: int = 64
    think: list[int] = field(default_factory=list)
    ent: list[float] = field(default_factory=list)
    queue: deque[int] = field(default_factory=deque)
    phase: str = "think"
    answer_tokens: int = 0
    fired: bool = False
    events: list[dict] = field(default_factory=list)
    steps: int = 0

    def next_forced(self, last_token: int | None, entropy: float | None = None) -> int | None:
        if last_token is not None:
            self._observe(last_token, entropy)
        self.steps += 1
        if self.queue:
            return self.queue.popleft()
        if self.fired and self.phase == "answer" and self.answer_tokens >= self.answer_budget + len(self.cue_ids):
            self.phase = "done"
            return EOS
        return None

    def _observe(self, tok: int, entropy: float | None) -> None:
        if self.phase == "think":
            if tok == THINK_OPEN and not self.think:
                return
            if tok == THINK_CLOSE:
                self.phase = "answer"
                return
            self.think.append(tok)
            if entropy is not None:
                self.ent.append(entropy)
            if not self.fired and self.trigger.check(self.think, self.ent):
                self.fired = True
                self.events.append({"controller": self.trigger.name, "fired_at_think_token": len(self.think),
                                    "step": self.steps})
                self.queue.extend([THINK_CLOSE, *self.cue_ids])
        elif self.phase == "answer":
            self.answer_tokens += 1
