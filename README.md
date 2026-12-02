# overthink

I ran Ministral 3 3B Reasoning (4-bit, [MLX](https://github.com/ml-explore/mlx)) on a 16 GB M4 MacBook and gave it math problems with an 8,192 token cap. On 26 of 56 it was still thinking when it hit the cap. Of the 30 where it stopped on its own, 28 were right.

So most of my failures weren't wrong answers. They were missing ones.

![Accuracy of six setups on the same 40 problems](assets/same40.png)

## Cutting it off

The blunt fix: if the model is still thinking at 4,000 tokens, close the thinking block, write `\boxed{` for it, and let it fill in the answer.

| 56 problems | Correct | Tokens per correct answer |
|---|---|---|
| No limit | 50.0% | 11,633 |
| Stop at 4,000 | 75.0% | 4,736 |

This turned 14 of the 26 unfinished attempts into correct answers and broke 1 of the 28 that were already right. The gain is 25 points (paired 95% bootstrap interval 12.5 to 37.5).

The limit matters. At 1,000 tokens accuracy falls to 39%, worse than leaving it alone. At 2,000 it is 57%, which I can't separate from no limit. I report every limit I tried, and none was chosen ahead of time.

![Accuracy against tokens per correct answer](assets/frontier.png)

## Teaching it from its own answers

I also tried fine-tuning on the laptop. For 32 training problems I sampled 4 solutions each and kept the correct ones that fit in memory (up to 2,900 tokens), which left 21 problems. Then I trained two LoRA adapters on those problems. One got the shortest correct solution of each, the other a random correct one. The two training sets differ in average length by only 15%.

| 40 problems | Correct | Never closed thinking | Mean tokens |
|---|---|---|---|
| No adapter | 55% | 40% | 5,532 |
| Shortest solutions | 75% | 25% | 4,115 |
| Random solutions | 35% | 62.5% | 6,566 |

I did not expect the random adapter to end up below the untouched model. The two adapters are 40 points apart (interval 22.5 to 57.5).

I wouldn't build on this yet. I trained each adapter once, on 21 examples, and tested with one attempt per problem. The interval only reflects which problems were drawn, not what another training seed or random pick would give. Repeating it is the next thing to do.

## Compared with the other options

Same 40 problems:

| Setup | Correct | Tokens per correct answer |
|---|---|---|
| Stop at 4,000 tokens | 82.5% | 4,239 |
| Adapter, shortest solutions | 75% | 5,487 |
| Ministral 3 3B Instruct, 4-bit | 75% | 2,749 |
| 8-bit Reasoning | 70% | 6,886 |
| 4-bit Reasoning | 55% | 10,057 |

Forty problems are too few to rank the top four. If you only want math answers on a laptop, Instruct is the cheapest of them.

## Quantization

Over the 56 problems, 8-bit scored 12.5 points above 4-bit (interval 1.8 to 23.2) and wrote shorter traces.

I fed identical reasoning traces to each precision and compared next-token probabilities against bf16:

| Precision | Mean KL from bf16 | Same top token |
|---|---|---|
| 8-bit | 0.0004 | 99.5% |
| 6-bit | 0.0014 | 98.9% |
| 4-bit | 0.0183 | 96.4% |

The gap stays flat over the 1,536 tokens I measured.

![KL from bf16 by precision](assets/fidelity.png)

## What didn't work

I went in expecting repetition loops and built a detector for them. What I mostly saw instead was long, varied, circular reasoning, and the detector, tuned on separate problems, never fired. An early exit based on entropy fired once in 56 problems. On 8 AIME problems, both Reasoning and Instruct got none right.

## Tokenizer checks

[tests/parity](tests/parity) runs 31 conversations through `mistral-common`, Transformers, mlx-lm and TRL and compares token ids.

mlx-lm and the `mistral-common` backends in Transformers and TRL matched `mistral-common` on all 31. The Jinja template mostly differs because it adds a default system prompt when you give none. With that prompt written out, 5 cases still differ:

* Three have the literal text `[THINK]` inside a message. Jinja turns it into a control token and `mistral-common` keeps it as text. I don't know which is intended.
* Two are already reported and closed upstream: empty reasoning ([#505](https://github.com/mistralai/mistral-common/issues/505)) and trailing spaces ([#424](https://github.com/mistralai/mistral-common/issues/424)).

Also worth knowing: I only got thinking blocks from this model when I passed the official system prompt.

## Limits

This is 40 MATH and 16 AMC 2023 problems, one attempt each, math only, on one machine. A longer cap would let more traces finish and would probably shrink the gaps. The token-limit results are replays: they reuse the original trace up to the cut and generate only the forced answer. I have not run the vLLM parity test.

## Running it

You need an Apple Silicon Mac and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --group hf
uv run pytest -q -m "not slow"
```

To rebuild the 40 problem comparison from the saved generations (no model needed):

```sh
uv run python scripts/phase5_report.py
```

To generate your own, where each full run takes an hour or more:

```sh
uv run python scripts/run_eval.py configs/eval/r1_4bit.toml
uv run python scripts/run_replay.py configs/controllers/c_b4k.toml
```

For the fine-tuning experiment:

```sh
uv run python scripts/run_eval.py configs/eval/dev_base_4bit.toml
uv run python scripts/run_eval.py configs/eval/pool_traces_4bit.toml
uv run python scripts/train_distill.py
uv run python scripts/run_eval.py configs/eval/d_short.toml
uv run python scripts/run_eval.py configs/eval/d_rand.toml
```

Runs save after every sample, so you can stop and resume.

## License

MIT. Problems come from MATH and other public benchmarks, which keep their own terms.
