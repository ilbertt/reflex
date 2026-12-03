# Backbone selection and integer inference

The published screen used eight questions, each with answer positions reversed, before fitting the native action head. Original checkpoints received ordinary two-option textual diagnostics. Qwen and Smol used the upstream chat formatting and the relative A/B logits at the next position. TinyStories used the same user content in its plain BPE input. The separate deployment path consumes raw bounded ASCII and returns numerical states to a native output head.

| Original checkpoint | Individual / 16 | Correct in both orders / 8 |
|---|---:|---:|
| v8 TinyStories-260K | 8 | 0 |
| SmolLM2-135M-Instruct | 8 | 0 |
| Qwen2.5-0.5B-Instruct | 10 | 3 |

The preregistered rule selected Qwen. Event identity, deferred versus immediate execution, and job-object selection each passed both orders. The result is a signal on three distinctions. This small panel cannot establish robustness to unseen intent, and position bias remains visible. Repeating the same inputs with the deployed quantization yielded 8/16 and 1/8, with two original successes lost. The independent language/behavior experiments elsewhere in v9 measure the adapted output modality.

## Quantization and execution

The pinned Qwen2.5 release uses 24 Qwen2 decoder layers, residual width 896, gated feed-forward width 4,864, 14 query heads and two KV heads of width 64. The tied vocabulary has 151,936 entries. We convert 493,961,216 matrix coefficients into signed eight-bit row weights, including the actual pretrained token embeddings. Each output row has its own float32 symmetric scale. Runtime activation vectors are quantized per token immediately before each matrix multiplication. Original BF16 norm weights and biases are widened to float32. The independent Hugging Face reference simulates quantization before its float matrix operations; integer accumulation in the freestanding implementation differs at some dynamic rounding boundaries.

The freestanding path reads input with the checkpoint's byte alphabet and merge ranks. The printable-ASCII input bound is 1,024 bytes with at most 128 tokens. Added-token boundaries are honored and the tokenizer returns byte end offsets for exact typed pointers. The 5,126-case randomized and boundary tokenizer audit matched all 87,025 original HF IDs and end offsets. Raw-deployment inference adds no chat wrapper or hidden system instruction. We compared the independent reference under that identical contract. Special strings within a human line remain ordinary textual data to the learned constructor; they cannot supply a native row.

The x86 implementation uses SSSE3 signed integer dot products with exact 32-bit accumulation. Query, key and value biases, split-half RoPE, grouped causal softmax, RMSNorm, residuals and SwiGLU all run inside the guest. The selected int8 weights and row scales occupy 496,104,448 bytes including a bounded RoPE table. The packed tokenizer occupies a separate RO/NX region. Full per-layer K/V buffers occupy 3,145,728 bytes for 128 tokens. The last-layer SwiGLU tap used by adaptation reserves another 2,490,368 bytes and the pre-RMS residual tap reserves 458,752 bytes. There are 357,826,560 dense integer MACs per input token excluding attention, token lookup and the native prediction head. The public text vocabulary projection is used only in diagnostics. A request computes a fresh causal prefill. The cache holds K/V vectors during that request.

Six printable requests supplied 51 tokens for two numerical comparisons. Across all six, native ARM C and x86 QEMU agreed on every published native row, typed object, and each component of ten fully captured arrays per request (token IDs, last state, last pre-normalization state, SwiGLU input to the final down projection, intermediate residual/Q/K, and native operation/field/pointer scores). Both successful installations and validator refusals were preserved. All 60 array comparisons had zero absolute error. In the independent Transformers W8A8 simulation on Metal, the worst flattened hidden-state cosine per request was 0.99713 with a largest absolute component difference of 10.20. Against original BF16 parameters using FP32 computation that cosine fell to 0.91512. This larger discrepancy includes quantization of both weights and activations. It does not imply a matching textual or native program.

On the M3 Pro, the six-prompt median time was 87.1 ms for the native C backbone including taps and state copying, 36.5 ms for the simulated quantized Transformers reference and 27.6 ms for the unquantized reference. These include different code paths and host/device transfers. The full guest parity study records preprocessing, prefill, action generation, serial wall time, guest boot and the matched host native-action time separately. QEMU TCG measurements concern emulated x86-64 on this ARM64 host.

## Source and reuse

Qwen2.5-0.5B-Instruct and SmolLM2-135M-Instruct are distributed under Apache-2.0. The v9 export changes Qwen matrix precision, stores scales and compiles a bounded BPE merge index. The official source SHA-256 values and Git revisions are pinned. The original weights remain available from the publishers and the released Reflex ELF carries the quantized model. [Pinned Qwen source](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) · [Qwen license](LICENSE-Qwen.txt) · [Pinned SmolLM2 source](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)

Run in a checkout with the documented PyTorch/Transformers research environment. The following steps recreate the numerical model and the host library from the original upstream files.

```bash
pkg=experiments.native_modality_v9.infer
python -m "$pkg.source" qwen /tmp/reflex9-qwen
python -m "$pkg.export" --source /tmp/reflex9-qwen --out /tmp/reflex9-q8
python -m "$pkg.native" --export /tmp/reflex9-q8 --out /tmp/reflex9-native
python -m "$pkg.audit" --source /tmp/reflex9-qwen \
  --lib /tmp/reflex9-native/reflex9-lm.so --out /tmp/reflex9-audit --device cpu
python -m "$pkg.token_audit" --source /tmp/reflex9-qwen \
  --lib /tmp/reflex9-native/reflex9-lm.so --out /tmp/reflex9-audit/tokenization.json
```

For the recorded Mac run, the PyTorch device was `mps`. The independent weights can be rebuilt on a CPU. Proximity of float intermediate values across different BLAS/GPU backends can differ. The exact guest and Mac C comparison uses the same quantized model and the terminal accepts only human text plus diagnostic reads. The original model screen is reproducible with `screen.py`, followed by `selection.py` and `quant_screen.py`. The protected-guest readback is reproducible with `guest_audit.py` and the selected released head.
