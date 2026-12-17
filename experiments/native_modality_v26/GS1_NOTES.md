# Native GS1 dynamic-choice provider

`gs1_provider.py` adapts the v24 numerical choice contract directly to the pinned GS1 `Engine`; it does not generate or parse text and has no keyword/semantic scoring fallback. Messages become structured native state, while candidate IDs are decimal positions. Returned scores are calibrated native `log_p_final` values (log probabilities), checked for exact shape, candidate order and finiteness. `index` is the first argmax and `ids` is always `range(len(choices))`. Calls are serialized and cancellation is checked around compilation/inference and through the Engine callback.

## Loading and availability

All snapshots are immutable full revisions and Apache-2.0:

| Size | Repository | Revision |
|---|---|---|
| 0.8B | `bigai/GS1-0.8B` | `cfd8b0eb8ba39b398d3d3750468792efbbfb01cd` |
| 2B | `bigai/GS1-2B` | `75a6585c091abd1ebf7d6f7785f8721cb773e158` |
| 4B | `bigai/GS1-4B` | `4b1d01425ec498181f94ce7d5bda637e7c22a3ee` |

```python
provider = GS1Provider.load("0.8B", local_files_only=True)
result = provider.choose(messages, choices, threading.Event())
provider.close()
```

Loading requires the separately installed native `gs1` runtime, compatible Transformers/Qwen3.5 dependencies, model weights and tokenizer assets. The native defaults are CUDA and BF16; use `device="cpu"` where supported, `precision="fp32"`, or pre-populate the HF cache for offline use. No snapshot, hardware compatibility or redistribution rights beyond the stated license were verified here; consult the model cards/license before deployment.

## Precision, batching and accounting

BF16 is native autocast, not a claim that every operation is BF16: decision-head compute follows checkpoint configuration, and GS1 performs probability normalization/log-softmax in FP32. `load(..., precision="fp32")` selects native FP32 language execution.

`choose()` uses the reference path and reports no prefix reuse. `choose_questions(messages, questions, cancelled, shared=True)` compiles all question branches over one state and requests native shared inference for text inputs. Each question is `{"id": str, "instructions": str, "choices": list[str]}`. The Engine's bounded, tenant-keyed cache can reuse the shared state prefix on warm calls; `reused` is state tokens only on an actual reported hit. This direct shared path is not a qualified CUDA-graph/runtime-profile performance claim.

`prefill` is `compiled.input_tokens`: logical native input tokens (state plus every question suffix), not character estimates or generated tokens. Batch results repeat whole-request `prefill`/`reused` totals, so do not sum them across answers. GS1 decisions have zero generated output tokens. `ms` includes compilation, inference and result validation.

## Tests and pending checks

`test_gs1.py` uses only stdlib unittest and fake native modules; importing the provider needs neither torch nor GS1. Coverage includes reversible candidate order, log-score/ID shape, malformed and nonfinite replies, pre/during/post cancellation, shared batching, pinned loading and idempotent close. Tests were not executed in this restricted pass. Real snapshot loading, native CPU/CUDA numerics, reference/shared parity, cache behavior, performance and lead-owned Boat integration remain pending.
