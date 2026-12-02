from __future__ import annotations

import json
from itertools import product
from pathlib import Path

from overthink.analysis.rq import load_rows
from overthink.controllers.build import build_trigger
from overthink.controllers.replay import plan_replay
from overthink.eval.metrics import aggregate, bootstrap

MODEL = "mlx-community/Ministral-3-3B-Reasoning-2512-4bit"
CUE_IDS = [1, 2, 3]


def score(rows: list[dict], cfg: dict) -> dict:
    plan = plan_replay(rows, lambda: build_trigger(cfg), CUE_IDS)
    fires_unclosed = sum(f is not None and not r["closed"] for r, f in plan)
    fires_good = sum(f is not None and r["closed"] and r["correct"] for r, f in plan)
    return {"fires": sum(f is not None for _, f in plan), "fires_on_unclosed": fires_unclosed,
            "fires_on_correct_closed": fires_good, "score": fires_unclosed - 2 * fires_good}


def write_cfg(name: str, ctl: dict, cue: str) -> None:
    lines = [f'name = "{name}"', 'baseline = "r1_4bit"', f'model = "{MODEL}"', 'quant = "4bit"',
             "temperature = 0.7", "top_p = 1.0", f'cue = "{cue}"', "batch_size = 4", "", "[controller]"]
    def emit(d: dict, prefix: str = "") -> None:
        for k, v in d.items():
            if k == "triggers":
                continue
            lines.append(f'{k} = "{v}"' if isinstance(v, str) else f"{k} = {v}")
    emit(ctl)
    if "triggers" in ctl:
        for t in ctl["triggers"]:
            lines += ["", "[[controller.triggers]]"]
            emit(t)
    Path("configs/controllers").mkdir(parents=True, exist_ok=True)
    Path(f"configs/controllers/{name}.toml").write_text("\n".join(lines) + "\n")


def main() -> None:
    dev = load_rows("results/dev_base_4bit__dev_pool")
    out: dict = {"n_dev_samples": len(dev), "dev_unclosed": sum(not r["closed"] for r in dev)}
    loop_grid = [{"type": "loop", "tau": t, "window": w, "every": 64, "n": 32} for t, w in product((0.03, 0.05, 0.1, 0.2, 0.3), (256, 512, 1024))]
    ent_grid = [{"type": "entropy", "h": h, "window": w, "tau": t, "every": 64, "n": 32}
                for h, w, t in product((0.15, 0.3, 0.5), (128, 256), (0.1, 0.3))]
    best = {}
    for kind, grid in (("loop", loop_grid), ("entropy", ent_grid)):
        res = [{"cfg": g, **score(dev, g)} for g in grid]
        out[kind] = res
        best[kind] = max(res, key=lambda r: (r["score"], r["cfg"].get("tau", 0), r["cfg"].get("window", 0)))["cfg"]
    out["best"] = best
    dev_budget = {}
    for B in (1024, 2048, 4096, 6144):
        p = Path(f"results/d_b{B // 1024}k__dev_pool/samples.jsonl")
        if p.exists():
            rows = load_rows(p.parent)
            est = bootstrap(aggregate(rows), "TPC", 2000)[0]
            acc = bootstrap(aggregate(rows), "avg@k", 2000)[0]
            dev_budget[B] = {"TPC": est, "avg@k": acc}
    out["dev_budget"] = dev_budget
    best_b = min(dev_budget, key=lambda b: dev_budget[b]["TPC"]) if dev_budget else 2048
    out["best_budget"] = best_b
    write_cfg("c_loop", best["loop"], "boxed")
    write_cfg("c_ent", best["entropy"], "boxed")
    write_cfg("c_comb", {"type": "combined", "triggers": [{"type": "budget", "budget": best_b}, best["loop"]]}, "boxed")
    Path("results/phase4").mkdir(parents=True, exist_ok=True)
    Path("results/phase4/tuning.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("best", "best_budget", "dev_budget")}, indent=1, default=str))


if __name__ == "__main__":
    main()
