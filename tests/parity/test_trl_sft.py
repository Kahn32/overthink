
from __future__ import annotations

import pytest

pytest.importorskip("trl")
pytest.importorskip("torch")

from datasets import Dataset
from transformers import LlamaConfig, LlamaForCausalLM, MistralCommonBackend
from trl import SFTConfig, SFTTrainer

from overthink.parity.fixtures import BY_NAME

EXPECTED = {
    ("test", "messages"): False,
    ("test", "prompt_completion"): False,
    ("finetuning", "messages"): True,
    ("finetuning", "prompt_completion"): False,
    ("agnostic", "messages"): True,
    ("agnostic", "prompt_completion"): True,
}


def _tiny_model():
    cfg = LlamaConfig(
        vocab_size=131072, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
    )
    return LlamaForCausalLM(cfg)


def _dataset(kind: str) -> Dataset:

    m = BY_NAME["reasoning_field_normal"].messages
    row = {"messages": m} if kind == "messages" else {"prompt": m[:-1], "completion": [m[-1]]}
    return Dataset.from_list([row])


@pytest.mark.parametrize(("mode", "kind"), list(EXPECTED), ids=lambda x: str(x))
def test_sft_trainer_with_mistral_common_backend(ctx, tmp_path, mode, kind):
    tok = MistralCommonBackend.from_pretrained(str(ctx.model_dir), mode=mode)
    cfg = SFTConfig(output_dir=str(tmp_path), report_to=[], per_device_train_batch_size=1, use_cpu=True)
    if not EXPECTED[(mode, kind)]:
        with pytest.raises(Exception, match="Expected last role"):
            SFTTrainer(model=_tiny_model(), args=cfg, train_dataset=_dataset(kind), processing_class=tok)
        return
    tr = SFTTrainer(model=_tiny_model(), args=cfg, train_dataset=_dataset(kind), processing_class=tok)
    ids = tr.train_dataset[0]["input_ids"]
    assert ids.count(34) == 1 and ids.count(35) == 1


def test_agnostic_generation_prompt_is_prefix_of_full_rendering(ctx):
    from trl.data_utils import _tokenize, common_prefix_length

    tok = MistralCommonBackend.from_pretrained(str(ctx.model_dir), mode="agnostic")
    for name in ["reasoning_chunks_normal", "reasoning_field_normal", "reasoning_chunks_empty_string",
                 "latex_in_reasoning", "multi_turn_earlier_reasoning_chunks"]:
        m = BY_NAME[name].messages
        if m[-1]["role"] != "assistant":
            m = [*m, {"role": "assistant", "content": [{"type": "thinking", "thinking": "x", "closed": True},
                                                        {"type": "text", "text": "y"}]}]
        prompt = _tokenize(tok, m[:-1], add_generation_prompt=True, chat_template=None, tools=None)["input_ids"]
        full = _tokenize(tok, m, chat_template=None, tools=None)["input_ids"]
        n = common_prefix_length(prompt, full)
        assert n == len(prompt), name
        assert full[n] == 34, name
