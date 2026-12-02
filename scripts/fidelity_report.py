import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

data = json.loads(Path("results/phase7/fidelity.json").read_text())
rng = np.random.default_rng(0)


def boot(vals: np.ndarray, b: int = 10000) -> tuple[float, float, float]:
    idx = rng.integers(0, len(vals), (b, len(vals)))
    m = vals[idx].mean(1)
    return float(vals.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


out: dict = {"n_sequences": data["n_sequences"], "tokens_per_sequence": data["tokens_per_sequence"], "per_quant": {}}
curves = {}
for q, seqs in data["per_quant"].items():
    kl = [np.array(s["kl"]) for s in seqs]
    top1 = [np.array(s["top1"]) for s in seqs]
    dl = [np.array(s["dlogp"]) for s in seqs]
    out["per_quant"][q] = {
        "kl": boot(np.array([k.mean() for k in kl])),
        "top1_agreement": boot(np.array([t.mean() for t in top1])),
        "mean_logp_shift_of_sampled_token": boot(np.array([d.mean() for d in dl])),
        "kl_first_512": boot(np.array([k[:512].mean() for k in kl])),
        "kl_last_512": boot(np.array([k[-512:].mean() for k in kl])),
        "frac_tokens_kl_above_0.1": float(np.mean(np.concatenate(kl) > 0.1)),
    }
    curves[q] = np.mean([k[: min(len(k) for k in kl)] for k in kl], axis=0)
Path("results/summary").mkdir(parents=True, exist_ok=True)
Path("results/summary/fidelity.json").write_text(json.dumps(out, indent=1))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
names = list(out["per_quant"])
est = [out["per_quant"][q]["kl"][0] for q in names]
lo = [out["per_quant"][q]["kl"][0] - out["per_quant"][q]["kl"][1] for q in names]
hi = [out["per_quant"][q]["kl"][2] - out["per_quant"][q]["kl"][0] for q in names]
colors = {"8bit": "C0", "6bit": "C1", "4bit": "C2"}
axes[0].bar(names, est, yerr=[lo, hi], capsize=4, color=[colors[n] for n in names])
axes[0].set_yscale("log")
axes[0].set_ylabel("mean KL(bf16 || quantized) per token (log scale)")
axes[0].set_title("Distance from bf16 along reasoning traces")
for q, c in curves.items():
    w = 64
    sm = np.convolve(c, np.ones(w) / w, mode="valid")
    axes[1].plot(np.arange(len(sm)) + w // 2, sm, label=q, color=colors[q])
axes[1].set_yscale("log")
axes[1].set_xlabel("token position in the trace")
axes[1].set_ylabel("KL (64-token moving average)")
axes[1].legend()
axes[1].set_title("Does the drift grow with context?")
fig.tight_layout()
fig.savefig("results/summary/fidelity.png", dpi=160)
for q, v in out["per_quant"].items():
    print(q, {k: (tuple(round(x, 5) for x in val) if isinstance(val, (list, tuple)) else round(val, 5)) for k, val in v.items()})
