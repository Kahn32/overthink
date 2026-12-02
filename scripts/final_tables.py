from __future__ import annotations

import json
from pathlib import Path

from overthink.analysis.frontier import deltas, point
from overthink.analysis.rq import PAPER_TABLE5_3B, load_rows
from overthink.eval.metrics import pass_at_k, summarize

RUNS = {"4-bit Reasoning": "r1_4bit", "8-bit Reasoning": "r2_8bit", "4-bit Instruct": "r5_instruct_4bit"}
COMMON = ["math500_subset", "amc23"]


def rows_for(prefix: str, benches: list[str]) -> list[dict]:
    dirs = [f"results/{prefix}__{b}" for b in benches if Path(f"results/{prefix}__{b}/samples.jsonl").exists()]
    return load_rows(*dirs) if dirs else []


def main() -> None:
    boot = 10000
    out: dict = {"common_set": "MATH-500 subset (40) + AMC 2023 (16), one sample per problem, 8192-token cap"}
    common = {k: rows_for(p, COMMON) for k, p in RUNS.items()}
    out["table"] = {}
    for k, rs in common.items():
        s = summarize(rs, b=boot)
        done = [r for r in rs if r["closed"]]
        out["table"][k] = {
            "n": len(rs), "avg@1": s["avg@k"], "mean_tokens": s["mean_tokens"], "median_tokens": s["median_tokens"],
            "unfinished_rate": s["trunc_rate"], "tokens_per_correct": s["TPC"], "seconds_per_correct_fair_share": s["SPC"],
            "accuracy_when_finished": sum(r["correct"] for r in done) / len(done) if done else None,
            "n_finished": len(done), "max_rep32": max(r["rep32"] for r in rs),
        }
    base = common["4-bit Reasoning"]
    out["paired_vs_4bit_reasoning"] = {k: deltas(base, rs, boot) for k, rs in common.items() if k != "4-bit Reasoning"}
    out["aime"] = {}
    for k in ("4-bit Reasoning", "4-bit Instruct"):
        rs = rows_for(RUNS[k], ["aime"])
        out["aime"][k] = {"n": len(rs), "pass@1": pass_at_k(rs, 1), "unfinished": sum(r["finish_reason"] == "length" for r in rs),
                          "mean_tokens": sum(r["n_tokens"] for r in rs) / max(1, len(rs))}
    out["paper_pass_at_16"] = PAPER_TABLE5_3B
    out["points"] = {k: point(rs, 5000) for k, rs in common.items()}
    Path("results/summary").mkdir(parents=True, exist_ok=True)
    Path("results/summary/phase3_tables.json").write_text(json.dumps(out, indent=1))
    for k, v in out["table"].items():
        print(f"{k:17s} n={v['n']} acc={v['avg@1']['est']:.3f} [{v['avg@1']['lo']:.3f},{v['avg@1']['hi']:.3f}] tok={v['mean_tokens']['est']:.0f} "
              f"unfinished={v['unfinished_rate']['est']:.3f} TPC={v['tokens_per_correct']['est']:.0f} acc|finished={v['accuracy_when_finished']:.3f} ({v['n_finished']})")
    for k, v in out["paired_vs_4bit_reasoning"].items():
        print(k, {m: (round(d["diff"], 3), round(d["lo"], 3), round(d["hi"], 3)) for m, d in v.items() if m in ("avg@k", "TPC", "mean_tokens", "loop_rate")})
    print(out["aime"])


if __name__ == "__main__":
    main()
