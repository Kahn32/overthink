
from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from overthink.parity.fixtures import Fixture


class PathUnavailable(RuntimeError):
    ...


@dataclass
class Context:

    model_dir: Path
    mlx_dir: Path | None = None
    _cache: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, make: Callable[[], Any]) -> Any:
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]


def _msgs(fx: Fixture) -> list[dict[str, Any]]:

    return copy.deepcopy(fx.messages)


def _ids(x: Any) -> list[int]:
    if hasattr(x, "keys") and "input_ids" in x:
        x = x["input_ids"]
    x = list(x)
    if x and isinstance(x[0], list):
        x = x[0]
    return [int(t) for t in x]



def mistral_common(ctx: Context, fx: Fixture) -> list[int]:
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.validator import ValidationMode
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = ctx.get(
        f"mc-{fx.mode}",
        lambda: MistralTokenizer.from_file(ctx.model_dir / "tekken.json", mode=ValidationMode(fx.mode)),
    )
    req = ChatCompletionRequest.from_openai(messages=_msgs(fx), tools=fx.tools)
    return list(tok.encode_chat_completion(req).tokens)



def hf_jinja(ctx: Context, fx: Fixture) -> list[int]:
    from transformers import PreTrainedTokenizerFast

    def make():
        t = PreTrainedTokenizerFast.from_pretrained(str(ctx.model_dir))
        t.chat_template = (ctx.model_dir / "chat_template.jinja").read_text()
        return t

    tok = ctx.get("hf_jinja", make)
    out = tok.apply_chat_template(
        _msgs(fx),
        tools=fx.tools,
        add_generation_prompt=fx.add_generation_prompt,
        tokenize=True,
        return_dict=False,
    )
    return _ids(out)



def _hf_mc(ctx: Context, fx: Fixture):
    from transformers import MistralCommonBackend

    return ctx.get(
        f"hf_mc-{fx.mode}",
        lambda: MistralCommonBackend.from_pretrained(str(ctx.model_dir), mode=fx.mode),
    )


def hf_mistral_common(ctx: Context, fx: Fixture) -> list[int]:
    tok = _hf_mc(ctx, fx)
    out = tok.apply_chat_template(
        _msgs(fx),
        tools=fx.tools,
        add_generation_prompt=fx.add_generation_prompt,
        tokenize=True,
        return_dict=False,
    )
    return _ids(out)



def vllm(ctx: Context, fx: Fixture) -> list[int]:
    try:
        try:
            from vllm.tokenizers.mistral import MistralTokenizer as VTok
        except ImportError:
            from vllm.transformers_utils.tokenizers.mistral import MistralTokenizer as VTok
    except ImportError as e:
        raise PathUnavailable(f"vllm not importable: {e}") from e
    tok = ctx.get("vllm", lambda: VTok.from_pretrained(str(ctx.model_dir)))
    out = tok.apply_chat_template(
        _msgs(fx), tools=fx.tools, add_generation_prompt=fx.add_generation_prompt, tokenize=True
    )
    return _ids(out)



def mlx_lm(ctx: Context, fx: Fixture) -> list[int]:
    if ctx.mlx_dir is None:
        raise PathUnavailable("no mlx_dir given")
    from mlx_lm.tokenizer_utils import load

    tok = ctx.get(f"mlx-{fx.mode}", lambda: load(ctx.mlx_dir, tokenizer_config_extra={"mode": fx.mode}))
    out = tok.apply_chat_template(
        _msgs(fx), tools=fx.tools, add_generation_prompt=fx.add_generation_prompt, tokenize=True
    )
    return _ids(out)



def _trl(ctx: Context, fx: Fixture, which: str) -> list[int]:
    try:
        from trl.data_utils import _tokenize
    except ImportError as e:
        raise PathUnavailable(f"trl not importable: {e}") from e
    if which == "mc":
        proc = _hf_mc(ctx, fx)
    else:
        proc = ctx.get("hf_jinja_obj", lambda: _jinja_tokenizer(ctx))
    out = _tokenize(
        proc,
        _msgs(fx),
        tools=fx.tools,
        chat_template=None,
        add_generation_prompt=fx.add_generation_prompt,
    )
    return _ids(out)


def _jinja_tokenizer(ctx: Context):
    from transformers import PreTrainedTokenizerFast

    t = PreTrainedTokenizerFast.from_pretrained(str(ctx.model_dir))
    t.chat_template = (ctx.model_dir / "chat_template.jinja").read_text()
    return t


def trl_mistral_common(ctx: Context, fx: Fixture) -> list[int]:
    return _trl(ctx, fx, "mc")


def trl_jinja(ctx: Context, fx: Fixture) -> list[int]:
    return _trl(ctx, fx, "jinja")


PATHS: dict[str, Callable[[Context, Fixture], list[int]]] = {
    "mistral_common": mistral_common,
    "hf_jinja": hf_jinja,
    "hf_mistral_common": hf_mistral_common,
    "vllm": vllm,
    "mlx_lm": mlx_lm,
    "trl_mistral_common": trl_mistral_common,
    "trl_jinja": trl_jinja,
}


@dataclass
class Outcome:
    ids: list[int] | None = None
    error: str | None = None
    unavailable: bool = False


def run_path(name: str, ctx: Context, fx: Fixture) -> Outcome:
    try:
        return Outcome(ids=PATHS[name](ctx, fx))
    except PathUnavailable as e:
        return Outcome(error=str(e), unavailable=True)
    except Exception as e:
        return Outcome(error=f"{type(e).__name__}: {str(e)[:300]}")


def diff_tokens(a: list[int], b: list[int], decode: Callable[[list[int]], str], context: int = 3) -> str:
    n = min(len(a), len(b))
    first = next((i for i in range(n) if a[i] != b[i]), n if len(a) != len(b) else -1)
    if first == -1:
        return "identical"
    lo = max(0, first - context)

    def side(x: list[int]) -> str:
        seg = x[lo : first + context + 1]
        return " ".join(f"{t}:{decode([t])!r}" for t in seg)

    return (
        f"len a={len(a)} b={len(b)}; first difference at index {first}\n"
        f"  a[{lo}:]  {side(a)}\n"
        f"  b[{lo}:]  {side(b)}"
    )
