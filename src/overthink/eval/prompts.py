
from __future__ import annotations

import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

SYSTEM_REPO = "mistralai/Ministral-3-3B-Reasoning-2512"
BOXED_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def system_prompt_text() -> str:
    return Path(hf_hub_download(SYSTEM_REPO, "SYSTEM_PROMPT.txt")).read_text()


def system_prompt_sha256() -> str:
    return hashlib.sha256(system_prompt_text().encode()).hexdigest()[:16]


def system_message() -> dict:
    sp = system_prompt_text()
    a, b = sp.find("[THINK]"), sp.find("[/THINK]")
    return {
        "role": "system",
        "content": [
            {"type": "text", "text": sp[:a]},
            {"type": "thinking", "thinking": sp[a + len("[THINK]") : b], "closed": True},
            {"type": "text", "text": sp[b + len("[/THINK]") :]},
        ],
    }


def user_text(question: str) -> str:
    return f"{question}\n\n{BOXED_INSTRUCTION}"


def build_prompt_ids(tokenizer, question: str, use_system: bool = True) -> list[int]:
    msgs = ([system_message()] if use_system else []) + [{"role": "user", "content": user_text(question)}]
    out = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    return [int(t) for t in (out["input_ids"] if hasattr(out, "keys") else out)]
