
from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx_lm import load
from mlx_lm.tuner.datasets import CacheDataset
from mlx_lm.tuner.trainer import TrainingArgs, train
from mlx_lm.tuner.utils import linear_to_lora_layers, print_trainable_parameters

from overthink.distill.dataset import PretokDataset


def train_adapter(model_repo: str, train_ds: PretokDataset, val_ds: PretokDataset, out_dir: Path, *,
                  rank: int = 8, scale: float = 20.0, num_layers: int = 16, lr: float = 1e-5,
                  iters: int = 300, batch_size: int = 1, max_seq_length: int = 4096,
                  grad_accumulation_steps: int = 4, steps_per_eval: int = 50, seed: int = 0) -> dict:
    mx.random.seed(seed)
    model, _ = load(model_repo)
    model.freeze()
    linear_to_lora_layers(model, num_layers, {"rank": rank, "scale": scale, "dropout": 0.0})
    print_trainable_parameters(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_file = out_dir / "adapters.safetensors"
    log: list[dict] = []

    class Callback:
        def on_train_loss_report(self, info):
            log.append({"type": "train", **{k: float(v) for k, v in info.items()}})

        def on_val_loss_report(self, info):
            log.append({"type": "val", **{k: float(v) for k, v in info.items()}})

    args = TrainingArgs(batch_size=batch_size, iters=iters, val_batches=-1, steps_per_report=10,
                        steps_per_eval=steps_per_eval, steps_per_save=max(50, iters // 4),
                        max_seq_length=max_seq_length, adapter_file=str(adapter_file),
                        grad_checkpoint=True, grad_accumulation_steps=grad_accumulation_steps)
    t0 = time.time()
    train(model, optim.Adam(learning_rate=lr), CacheDataset(train_ds), CacheDataset(val_ds), args=args,
          training_callback=Callback())
    cfg = {"model": model_repo, "rank": rank, "scale": scale, "num_layers": num_layers, "lr": lr, "iters": iters,
           "batch_size": batch_size, "grad_accumulation_steps": grad_accumulation_steps,
           "max_seq_length": max_seq_length, "seed": seed, "train_examples": len(train_ds),
           "val_examples": len(val_ds), "seconds": time.time() - t0,
           "fine_tune_type": "lora", "lora_parameters": {"rank": rank, "scale": scale, "dropout": 0.0}}
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=1))
    (out_dir / "train_log.json").write_text(json.dumps(log))
    return cfg
