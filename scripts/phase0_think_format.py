
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from huggingface_hub import hf_hub_download
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

REPO = sys.argv[1] if len(sys.argv) > 1 else "mlx-community/Ministral-3-3B-Reasoning-2512-4bit"
PROMPTS = [
    "What is the sum of the first 10 positive integers?",
    "Solve for x: 3x + 7 = 28. Put the final answer in \\boxed{}.",
    "How many positive divisors does 360 have? Put the final answer in \\boxed{}.",
]
MAX_TOKENS = 3000
OUT = Path("results/phase0/think_format.json")
SYSTEM_REPO = "mistralai/Ministral-3-3B-Reasoning-2512"


def official_system_message() -> dict:
    sp = Path(hf_hub_download(SYSTEM_REPO, "SYSTEM_PROMPT.txt")).read_text()
    a, b = sp.find("[THINK]"), sp.find("[/THINK]")
    return {
        "role": "system",
        "content": [
            {"type": "text", "text": sp[:a]},
            {"type": "thinking", "thinking": sp[a + len("[THINK]") : b], "closed": True},
            {"type": "text", "text": sp[b + len("[/THINK]") :]},
        ],
    }


def main() -> None:
    model, tok = load(REPO)
    inner = tok._tokenizer
    think_open = inner.convert_tokens_to_ids("[THINK]")
    think_close = inner.convert_tokens_to_ids("[/THINK]")
    record: dict = {
        "repo": REPO,
        "special_ids": {"[THINK]": think_open, "[/THINK]": think_close},
        "plain_encode_of_literal_tags": {
            s: tok.encode(s, add_special_tokens=False) for s in ["[THINK]", "[/THINK]"]
        },
        "samples": [],
    }
    variants = {"no_system": [], "official_system_chunks": [official_system_message()]}
    jobs = [(v, i, p) for v, pre in variants.items() for i, p in enumerate(PROMPTS)]
    for variant, i, p in jobs:
        msgs = variants[variant] + [{"role": "user", "content": p}]
        text_prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids_prompt = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        mx.random.seed(i)
        sampler = make_sampler(temp=0.7)
        out_ids: list[int] = []
        t0 = time.time()
        finish = None
        for r in stream_generate(model, tok, ids_prompt, max_tokens=MAX_TOKENS, sampler=sampler):
            out_ids.append(r.token)
            finish = r.finish_reason
        secs = time.time() - t0
        record["samples"].append(
            {
                "variant": variant,
                "prompt": p,
                "prompt_rendered_text": text_prompt,
                "prompt_ids_head": ids_prompt[:12],
                "prompt_ids_len": len(ids_prompt),
                "prompt_ids_decoded_keep_special": inner.decode(ids_prompt, skip_special_tokens=False),
                "n_generated": len(out_ids),
                "finish_reason": finish,
                "seconds": round(secs, 1),
                "index_of_think_open": [j for j, t in enumerate(out_ids) if t == think_open],
                "index_of_think_close": [j for j, t in enumerate(out_ids) if t == think_close],
                "first_20_ids": out_ids[:20],
                "decoded_keep_special": inner.decode(out_ids, skip_special_tokens=False),
                "decoded_skip_special": inner.decode(out_ids, skip_special_tokens=True),
            }
        )
        print(variant, i, len(out_ids), finish, round(secs, 1), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
