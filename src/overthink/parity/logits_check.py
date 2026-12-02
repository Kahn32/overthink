
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MLX_REPO = "mlx-community/Ministral-3-3B-Reasoning-2512-bf16"
HF_REPO = "mistralai/Ministral-3-3B-Reasoning-2512"
HF_PATTERNS = ["*.json", "*.jinja", "*.txt", "model-0000*.safetensors", "model.safetensors.index.json"]

USER_PROMPTS = [
    "What is 2+3?",
    "Compute the derivative of x^3 * sin(x).",
    "Name the capital of France in one word.",
    "If 3x + 7 = 28, what is x?",
    "List the first five prime numbers.",
]


def build_prompt_ids(tok) -> list[list[int]]:
    from huggingface_hub import hf_hub_download

    sp = Path(hf_hub_download(HF_REPO, "SYSTEM_PROMPT.txt")).read_text()
    a, b = sp.find("[THINK]"), sp.find("[/THINK]")
    system = {
        "role": "system",
        "content": [
            {"type": "text", "text": sp[:a]},
            {"type": "thinking", "thinking": sp[a + 7 : b], "closed": True},
            {"type": "text", "text": sp[b + 8 :]},
        ],
    }
    out = []
    for u in USER_PROMPTS:
        ids = tok.apply_chat_template(
            [system, {"role": "user", "content": u}], tokenize=True, add_generation_prompt=True
        )
        out.append(list(ids))
    return out


def mlx_logits(prompt_ids: list[list[int]]) -> list[np.ndarray]:
    import mlx.core as mx
    from mlx_lm import load

    model, _ = load(MLX_REPO)
    res = []
    for ids in prompt_ids:
        lg = model(mx.array([ids]))[0].astype(mx.float32)
        mx.eval(lg)
        res.append(np.array(lg))
    return res


def hf_logits(prompt_ids: list[list[int]]) -> list[np.ndarray]:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import Mistral3ForConditionalGeneration

    path = snapshot_download(HF_REPO, allow_patterns=HF_PATTERNS)
    model = Mistral3ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16)
    model.eval()
    res = []
    with torch.no_grad():
        for ids in prompt_ids:
            out = model(input_ids=torch.tensor([ids])).logits[0].float()
            res.append(out.numpy())
    return res


def compare(a: list[np.ndarray], b: list[np.ndarray]) -> dict:
    rows = []
    for x, y in zip(a, b, strict=True):
        top_x = np.argsort(-x, axis=-1)[:, :5]
        top_y = np.argsort(-y, axis=-1)[:, :5]
        set_agree = np.mean([len(set(p) & set(q)) / 5 for p, q in zip(top_x, top_y, strict=True)])
        rows.append(
            {
                "positions": int(x.shape[0]),
                "max_abs_diff_all_positions": float(np.abs(x - y).max()),
                "max_abs_diff_last_position": float(np.abs(x[-1] - y[-1]).max()),
                "top1_agree_all_positions": float(np.mean(top_x[:, 0] == top_y[:, 0])),
                "top5_set_overlap_mean": float(set_agree),
                "top5_identical_last_position": bool(set(top_x[-1]) == set(top_y[-1])),
                "logit_abs_max_mlx": float(np.abs(x).max()),
            }
        )
    return {"per_prompt": rows}


def run(out: Path = Path("results/phase0/logits_check.json")) -> dict:
    from mlx_lm import load

    _, tok = load(MLX_REPO)
    prompt_ids = build_prompt_ids(tok)
    del tok
    a = mlx_logits(prompt_ids)
    import mlx.core as mx

    mx.clear_cache()
    b = hf_logits(prompt_ids)
    result = {
        "mlx_repo": MLX_REPO,
        "hf_repo": HF_REPO,
        "prompts": USER_PROMPTS,
        "prompt_token_counts": [len(p) for p in prompt_ids],
        **compare(a, b),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
