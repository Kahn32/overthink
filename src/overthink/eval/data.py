
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


@dataclass(frozen=True)
class Problem:
    id: str
    source: str
    question: str
    gold: str
    meta: dict = field(default_factory=dict)


def normalize_gold(ans: object) -> str:
    s = str(ans).strip()
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    if re.fullmatch(r"0+\d+", s):
        s = s.lstrip("0")
    return s


def _revision(repo: str) -> str:
    return HfApi().dataset_info(repo).sha


def _file(repo: str, fn: str) -> str:
    return hf_hub_download(repo, fn, repo_type="dataset")


def _rows(path: str) -> list[dict]:
    if path.endswith(".jsonl"):
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    import pandas as pd

    return pd.read_parquet(path).to_dict("records")


def load_math500() -> tuple[list[Problem], dict]:
    repo = "HuggingFaceH4/MATH-500"
    rows = _rows(_file(repo, "test.jsonl"))
    ps = [Problem(r["unique_id"], "math500", r["problem"], normalize_gold(r["answer"]),
                  {"level": r["level"], "subject": r["subject"]}) for r in rows]
    return ps, {"repo": repo, "revision": _revision(repo)}


def math500_subset(n: int = 200, seed: int = 0, path: Path = Path("data/math500_subset.json")) -> list[Problem]:
    ps, info = load_math500()
    by_id = {p.id: p for p in ps}
    if path.exists():
        ids = json.loads(path.read_text())["ids"]
    else:
        ids = sorted(random.Random(seed).sample(sorted(by_id), n))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"seed": seed, "n": n, **info, "ids": ids}, indent=1))
    return [by_id[i] for i in ids]


def load_aime() -> tuple[list[Problem], dict]:
    r24, r25 = "HuggingFaceH4/aime_2024", "opencompass/AIME2025"
    ps = [Problem(f"aime2024-{r['id']}", "aime2024", r["problem"], normalize_gold(r["answer"]))
          for r in _rows(_file(r24, "data/train-00000-of-00001.parquet"))]
    for part in ("I", "II"):
        for i, r in enumerate(_rows(_file(r25, f"aime2025-{part}.jsonl")), 1):
            ps.append(Problem(f"aime2025-{part}-{i}", "aime2025", r["question"], normalize_gold(r["answer"])))
    return ps, {"repos": {r24: _revision(r24), r25: _revision(r25)}}


def load_amc23() -> tuple[list[Problem], dict]:
    repo = "math-ai/amc23"
    rows = _rows(_file(repo, "test-00000-of-00001.parquet"))
    ps = [Problem(f"amc23-{r['id']}", "amc23", r["question"], normalize_gold(r["answer"])) for r in rows]
    return ps, {"repo": repo, "revision": _revision(repo)}


def load_benchmark(name: str) -> tuple[list[Problem], dict]:
    if name == "math500_subset":
        ps = math500_subset()
        return ps, json.loads(Path("data/math500_subset.json").read_text())
    if name == "aime":
        return load_aime()
    if name == "amc23":
        return load_amc23()
    if name == "dev_pool":
        items = json.loads(Path("data/pool/dev.json").read_text())
        ps = [Problem(i["id"], "math500", i["question"], normalize_gold(i["gold"]), {"level": str(i["level"])})
              for i in items]
        return ps, json.loads(Path("data/pool/stats.json").read_text())
    if name == "train_pool":
        items = [i for i in json.loads(Path("data/pool/train.json").read_text()) if i["level"] in (2, 3, 4)]
        ps = [Problem(i["id"], "math500", i["question"], normalize_gold(i["gold"]), {"level": str(i["level"])})
              for i in items]
        return ps, json.loads(Path("data/pool/stats.json").read_text())
    raise ValueError(f"unknown benchmark {name!r}")


def expected_length_rank(p: Problem) -> float:
    base = {"aime2024": 3e6, "aime2025": 3e6, "amc23": 2e6, "math500": 0}[p.source]
    return base + float(p.meta.get("level", 0) or 0)


def take(problems: list[Problem], n: int, seed: int = 0) -> list[Problem]:
    order = sorted(problems, key=lambda p: p.id)
    random.Random(seed).shuffle(order)
    return order[:n]
