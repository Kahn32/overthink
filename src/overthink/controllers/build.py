
from __future__ import annotations

from collections.abc import Callable

from overthink.controllers.core import (
    Combined,
    EntropyExit,
    ExitController,
    LoopExit,
    ThinkBudget,
    Trigger,
)

CUES = {"boxed": "\\boxed{", "final_answer": "\n\nFinal answer: \\boxed{"}


def build_trigger(cfg: dict) -> Trigger:
    kind = cfg["type"]
    if kind == "budget":
        return ThinkBudget(cfg["budget"])
    if kind == "loop":
        return LoopExit(cfg.get("n", 32), cfg.get("window", 512), cfg.get("every", 64), cfg.get("tau", 0.3))
    if kind == "entropy":
        return EntropyExit(cfg.get("window", 256), cfg.get("h", 0.3), cfg.get("n", 32), cfg.get("tau", 0.3),
                           cfg.get("every", 64))
    if kind == "combined":
        return Combined([build_trigger(c) for c in cfg["triggers"]])
    raise ValueError(f"unknown controller type {kind!r}")


def needs_entropy(cfg: dict) -> bool:
    return cfg["type"] == "entropy" or (cfg["type"] == "combined" and any(needs_entropy(c) for c in cfg["triggers"]))


def processors_for(cfg: dict, tokenizer, cue: str = "boxed", answer_budget: int = 64) -> Callable:
    from overthink.controllers.mlx_hook import ControllerProcessor

    cue_ids = [int(t) for t in tokenizer.encode(CUES[cue], add_special_tokens=False)]

    def make(_job) -> list:
        ctrl = ExitController(build_trigger(cfg), cue_ids, answer_budget)
        return [ControllerProcessor(ctrl, needs_entropy=needs_entropy(cfg))]

    return make
