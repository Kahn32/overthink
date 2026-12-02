
from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from overthink.eval.data import Problem, load_benchmark
from overthink.eval.parse import last_boxed

REPO = "EleutherAI/hendrycks_math"
SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
            "number_theory", "prealgebra", "precalculus"]
NGRAM = 13


def normalize_text(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split()


def ngrams(tokens: list[str], n: int = NGRAM) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


@dataclass
class PoolItem:
    id: str
    question: str
    gold: str
    level: int
    subject: str


def load_raw() -> tuple[list[PoolItem], str]:
    rev = HfApi().dataset_info(REPO).sha
    items: list[PoolItem] = []
    import pandas as pd

    for sub in SUBJECTS:
        df = pd.read_parquet(hf_hub_download(REPO, f"{sub}/train-00000-of-00001.parquet", repo_type="dataset"))
        for i, r in enumerate(df.to_dict("records")):
            lvl = re.search(r"\d", str(r["level"]))
            gold = last_boxed(r["solution"])
            if gold is None or not lvl:
                continue
            items.append(PoolItem(f"{sub}-{i}", r["problem"], gold, int(lvl.group()), sub))
    return items, rev


def is_single_answer(item: PoolItem) -> bool:
    q = item.question.lower()
    if re.search(r"\b(prove|show that|justify|explain why)\b", q):
        return False
    if re.search(r"\(a\)|\(b\)|part a|part b", q):
        return False
    return len(item.gold) <= 60 and "\\text{ or }" not in item.gold


def decontaminate(items: list[PoolItem], eval_problems: list[Problem]) -> tuple[list[PoolItem], list[dict]]:
    eval_grams: set[tuple[str, ...]] = set()
    eval_norm: set[str] = set()
    for p in eval_problems:
        toks = normalize_text(p.question)
        eval_grams |= ngrams(toks)
        eval_norm.add(" ".join(toks))
    kept, removed = [], []
    for it in items:
        toks = normalize_text(it.question)
        if " ".join(toks) in eval_norm:
            removed.append({"id": it.id, "reason": "exact"})
        elif ngrams(toks) & eval_grams:
            removed.append({"id": it.id, "reason": "13gram"})
        else:
            kept.append(it)
    return kept, removed


def all_eval_problems() -> list[Problem]:
    out: list[Problem] = []
    for name in ("math500_full", "aime", "amc23"):
        if name == "math500_full":
            from overthink.eval.data import load_math500

            out += load_math500()[0]
        else:
            out += load_benchmark(name)[0]
    return out


def build_pool(levels: tuple[int, ...] = (1, 2, 3, 4), dev_size: int = 100, seed: int = 0,
               out: Path = Path("data/pool")) -> dict:
    items, rev = load_raw()
    n_raw = len(items)
    items = [i for i in items if i.level in levels and is_single_answer(i)]
    n_filtered = len(items)
    items, removed = decontaminate(items, all_eval_problems())
    items.sort(key=lambda i: i.id)
    random.Random(seed).shuffle(items)
    dev, train = items[:dev_size], items[dev_size:]
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev.json").write_text(json.dumps([asdict(i) for i in dev], indent=0))
    (out / "train.json").write_text(json.dumps([asdict(i) for i in train], indent=0))
    stats = {"source": REPO, "revision": rev, "levels": list(levels), "raw_with_boxed_answer": n_raw,
             "after_level_and_single_answer_filter": n_filtered, "removed_by_decontamination": len(removed),
             "removed_exact": sum(r["reason"] == "exact" for r in removed),
             "removed_13gram": sum(r["reason"] == "13gram" for r in removed),
             "dev": len(dev), "train": len(train), "seed": seed}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    (out / "removed.json").write_text(json.dumps(removed))
    return stats
