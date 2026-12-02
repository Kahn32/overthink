
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from overthink.eval.metrics import is_loop


def length_histograms(runs: dict[str, list[dict]], out: Path, bins: int = 40) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    allv = np.concatenate([[r["n_tokens"] for r in rs] for rs in runs.values()])
    edges = np.logspace(np.log10(max(1, allv.min())), np.log10(allv.max() + 1), bins)
    for label, rs in runs.items():
        ax.hist([r["n_tokens"] for r in rs], bins=edges, alpha=0.5, label=label)
    ax.set_xscale("log")
    ax.axvline(allv.max(), color="gray", ls=":", lw=1)
    ax.set_xlabel("output tokens (dotted line: token cap)")
    ax.set_ylabel("samples")
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def accuracy_vs_length(runs: dict[str, list[dict]], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, rs in runs.items():
        by: dict[str, list[dict]] = {}
        for r in rs:
            by.setdefault(r["problem_id"], []).append(r)
        x = [np.mean([r["n_tokens"] for r in v]) for v in by.values()]
        y = [np.mean([r["correct"] for r in v]) for v in by.values()]
        ax.scatter(x, y, s=12, alpha=0.5, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("mean output tokens per problem")
    ax.set_ylabel("accuracy per problem")
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def entropy_traces(rows: list[dict], out: Path, n: int = 10, tau: float = 0.3, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    with_e = [r for r in rows if r.get("entropy_blocks")]
    loops = [r for r in with_e if is_loop(r, tau)]
    clean = [r for r in with_e if not is_loop(r, tau)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, group, title in ((axes[0], loops, "did not finish within the cap"), (axes[1], clean, "finished")):
        pick = rng.permutation(len(group))[:n]
        for i in pick:
            e = group[i]["entropy_blocks"]
            ax.plot(np.arange(len(e)) * 64, e, alpha=0.6, lw=1)
        ax.set_title(f"{title} (n={len(pick)} of {len(group)})")
        ax.set_xlabel("token position")
    axes[0].set_ylabel("mean entropy (nats) per 64 tokens")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def memory_figure(weights_gb: dict[str, float], kv_bytes_per_token: int, limit_gb: float, out: Path,
                  tokens: int = 8192, sessions: tuple[int, ...] = (1, 2, 4)) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    kv = kv_bytes_per_token * tokens / 1e9
    labels = list(weights_gb)
    width = 0.2
    for j, n in enumerate(sessions):
        xs = [i + (j - 1) * width for i in range(len(labels))]
        ax.bar(xs, [weights_gb[q] for q in labels], width, color="#9aa5b1", label="weights" if j == 0 else None)
        ax.bar(xs, [n * kv] * len(labels), width, bottom=[weights_gb[q] for q in labels],
               color=f"C{j}", label=f"KV cache, {n} session{'s' if n > 1 else ''}")
    ax.axhline(limit_gb, color="red", ls="--", lw=1)
    ax.text(len(labels) - 0.5, limit_gb + 0.15, f"safe limit found on this 16 GB Mac, other apps open ({limit_gb:g} GB)", ha="right", fontsize=8, color="red")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("GB")
    ax.set_title(f"Memory for thinking sessions of {tokens:,} tokens")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
