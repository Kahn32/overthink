
from __future__ import annotations

from pathlib import Path

import pytest
from huggingface_hub import snapshot_download

from overthink.parity.paths import Context

OFFICIAL = "mistralai/Ministral-3-3B-Reasoning-2512"
MLX = "mlx-community/Ministral-3-3B-Reasoning-2512-4bit"
TOKENIZER_FILES = ["*.json", "*.jinja", "*.txt"]


@pytest.fixture(scope="session")
def model_dir() -> Path:
    return Path(snapshot_download(OFFICIAL, allow_patterns=TOKENIZER_FILES))


@pytest.fixture(scope="session")
def ctx(model_dir: Path) -> Context:
    mlx_dir = Path(snapshot_download(MLX, allow_patterns=TOKENIZER_FILES))
    return Context(model_dir=model_dir, mlx_dir=mlx_dir)
