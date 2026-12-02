
from __future__ import annotations

import pytest

from overthink.parity.compare import has_system, with_default_system
from overthink.parity.fixtures import FIXTURES, Fixture
from overthink.parity.paths import PATHS, diff_tokens, run_path

MC_BACKED = ["hf_mistral_common", "mlx_lm", "trl_mistral_common"]
IDS = [f.name for f in FIXTURES]



JINJA_VS_MC_KNOWN: dict[str, str] = {
    "reasoning_field_empty_string": (
        "mistral-common #505: empty reasoning gives [THINK][/THINK] in the tokenizer, nothing in the "
        "template. Fixed on main by PR #506 (merged 2026-12-01, verified on commit 6a57037); not in the "
        "released 1.13.1. Remove this entry once a release contains it."
    ),
    "assistant_trailing_space": (
        "mistral-common #424: the tokenizer strips a trailing space in assistant text, the template keeps it. "
        "Closed 2026-11-19. Verified: the shipped and the generated template both agree with the tokenizer "
        "on mistral-common main (commit 6a57037) and both differ on the released 1.13.1 (2026-11-02)."
    ),
    "reasoning_chunks_contains_literal_think_tag": (
        "Literal text '[THINK]' inside content becomes control token 34 on the HF fast-tokenizer path "
        "and plain text pieces in mistral-common. Not reported upstream as far as the survey found."
    ),
    "reasoning_field_contains_literal_think_tag": (
        "Same as above, with a literal '[/THINK]' inside reasoning (control token 35 vs text pieces)."
    ),
    "user_text_contains_literal_think_tags": (
        "Same as above, in a user message: user text can inject control tokens on the HF fast path."
    ),
}


def _ids(ctx, name: str, fx: Fixture) -> list[int]:
    out = run_path(name, ctx, fx)
    if out.unavailable:
        pytest.skip(out.error)
    assert out.error is None, f"{name} rejected fixture {fx.name}: {out.error}"
    assert out.ids is not None
    return out.ids


def _assert_same(ctx, a: list[int], b: list[int], label: str) -> None:
    if a != b:
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        mt = MistralTokenizer.from_file(ctx.model_dir / "tekken.json")
        dec = lambda ids: mt.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)
        pytest.fail(f"{label}\n{diff_tokens(a, b, dec)}")


@pytest.mark.parametrize("path", MC_BACKED)
@pytest.mark.parametrize("fx", FIXTURES, ids=IDS)
def test_mistral_common_backed_paths_match_reference(ctx, fx, path):
    ref = _ids(ctx, "mistral_common", fx)
    _assert_same(ctx, ref, _ids(ctx, path, fx), f"{path} vs mistral_common on {fx.name}")


def _jinja_param(fx: Fixture):
    marks = []
    if fx.name in JINJA_VS_MC_KNOWN:
        marks.append(pytest.mark.xfail(strict=True, reason=JINJA_VS_MC_KNOWN[fx.name]))
    return pytest.param(fx, id=fx.name, marks=marks)


@pytest.mark.parametrize("fx", [_jinja_param(f) for f in FIXTURES])
def test_hf_jinja_matches_mistral_common(ctx, fx):
    ref = _ids(ctx, "mistral_common", with_default_system(fx, ctx.model_dir))
    _assert_same(ctx, ref, _ids(ctx, "hf_jinja", fx), f"hf_jinja vs mistral_common on {fx.name}")


@pytest.mark.parametrize("fx", [f for f in FIXTURES if not has_system(f)], ids=lambda f: f.name)
def test_hf_jinja_injects_default_system_prompt_mistral_common_does_not(ctx, fx):
    jinja = _ids(ctx, "hf_jinja", fx)
    mc = _ids(ctx, "mistral_common", fx)
    assert len(jinja) > len(mc)
    sys_ids = _ids(ctx, "mistral_common", with_default_system(fx, ctx.model_dir))
    assert len(sys_ids) > len(mc)


@pytest.mark.parametrize("fx", FIXTURES, ids=IDS)
def test_trl_jinja_equals_hf_jinja(ctx, fx):
    _assert_same(ctx, _ids(ctx, "hf_jinja", fx), _ids(ctx, "trl_jinja", fx), f"trl_jinja on {fx.name}")


@pytest.mark.parametrize("fx", FIXTURES, ids=IDS)
def test_vllm_matches_mistral_common(ctx, fx):
    ref = _ids(ctx, "mistral_common", fx)
    _assert_same(ctx, ref, _ids(ctx, "vllm", fx), f"vllm vs mistral_common on {fx.name}")


def test_think_markers_are_single_control_tokens(ctx):
    from transformers import MistralCommonBackend

    tok = MistralCommonBackend.from_pretrained(str(ctx.model_dir))
    assert tok.convert_tokens_to_ids("[THINK]") == 34
    assert tok.convert_tokens_to_ids("[/THINK]") == 35
    assert tok.encode("[THINK]", add_special_tokens=False) != [34]
    assert tok.encode("[/THINK]", add_special_tokens=False) != [35]


def test_chunked_reasoning_contains_control_tokens_once(ctx):
    fx = next(f for f in FIXTURES if f.name == "reasoning_chunks_normal")
    ids = _ids(ctx, "mistral_common", fx)
    assert ids.count(34) == 1 and ids.count(35) == 1
    assert ids.index(34) < ids.index(35)


def test_known_paths_registered():
    assert set(PATHS) >= {"mistral_common", "hf_jinja", "hf_mistral_common", "vllm", "mlx_lm"}
