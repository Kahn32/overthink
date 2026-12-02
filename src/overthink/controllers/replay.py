from __future__ import annotations

from collections.abc import Callable

from overthink.controllers.core import EOS, ExitController, Trigger

TriggerFactory = Callable[[], Trigger]


def fire_point(ids: list[int], make_trigger: TriggerFactory, cue_ids: list[int],
               entropy_blocks: list[float] | None = None, block: int = 64) -> int | None:
    ctrl = ExitController(make_trigger(), cue_ids)
    last: int | None = None
    ent: float | None = None
    for i, tok in enumerate(ids):
        forced = ctrl.next_forced(last, ent)
        if forced is not None:
            return i
        last = tok
        if entropy_blocks:
            b = min(i // block, len(entropy_blocks) - 1)
            ent = entropy_blocks[b]
    ctrl.next_forced(last, ent)
    return len(ids) if ctrl.queue else None


def assemble(prefix: list[int], cue_ids: list[int], continuation: list[int], close_id: int = 35) -> list[int]:
    return [*prefix, close_id, *cue_ids, *continuation]


def finish_reason_for(continuation: list[int], finish: str) -> str:
    return "stop" if finish == "stop" or (continuation and continuation[-1] == EOS) else finish


def plan_replay(rows: list[dict], make_trigger: TriggerFactory, cue_ids: list[int]) -> list[tuple[dict, int | None]]:
    return [(r, fire_point(r["output_ids"], make_trigger, cue_ids, r.get("entropy_blocks"))) for r in rows]
