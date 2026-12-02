
from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

from overthink.parity.fixtures import Fixture, think, txt


def has_system(fx: Fixture) -> bool:
    return any(m["role"] == "system" for m in fx.messages)


def default_system_message(model_dir: Path) -> dict:
    sp = (model_dir / "SYSTEM_PROMPT.txt").read_text()
    a, b = sp.find("[THINK]"), sp.find("[/THINK]")
    return {
        "role": "system",
        "content": [txt(sp[:a]), think(sp[a + len("[THINK]") : b]), txt(sp[b + len("[/THINK]") :])],
    }


def with_default_system(fx: Fixture, model_dir: Path) -> Fixture:
    if has_system(fx):
        return fx
    return dataclasses.replace(
        fx, messages=[default_system_message(model_dir), *copy.deepcopy(fx.messages)]
    )
