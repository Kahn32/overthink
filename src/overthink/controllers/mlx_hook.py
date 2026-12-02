
from __future__ import annotations

import mlx.core as mx

from overthink.controllers.core import ExitController


class ControllerProcessor:
    def __init__(self, controller: ExitController, needs_entropy: bool = False):
        self.c = controller
        self.needs_entropy = needs_entropy
        self.calls = 0
        self._pending: mx.array | None = None

    @property
    def events(self) -> list[dict]:
        return self.c.events

    def __call__(self, context: mx.array, logits: mx.array) -> mx.array:
        last = None if self.calls == 0 else int(context[-1].item())
        ent = float(self._pending.item()) if (self._pending is not None and last is not None) else None
        self.calls += 1
        forced = self.c.next_forced(last, ent)
        if self.needs_entropy:
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            self._pending = -(mx.exp(lp) * lp).sum()
        if forced is None:
            return logits
        v = logits.shape[-1]
        mask = mx.arange(v) == forced
        return mx.where(mask, mx.zeros_like(logits), mx.full(logits.shape, -1e9, dtype=logits.dtype))
