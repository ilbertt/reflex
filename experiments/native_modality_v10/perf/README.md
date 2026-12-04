# Where Qwen spends its time

V10 profiles the exact Qwen2.5-0.5B W8A8 backbone, tokenizer and selected v9 LoRA/numerical head. On the ten-token request “Set the maximum wait to 73 ms.” the instrumented cold QEMU guest spent **5,483 ms in prefill**, 0.427 ms in tokenization, 4.178 ms in the numerical readout and 0.075 ms in ABI validation/compilation on the first observation. Serial wall time was 5,492 ms. The v9 timing run's 6.42 s is consistent with the cost of this emulated transformer prefill. The head emits up to two numerical action rows in one call. There are zero autoregressive generation steps. The small public timing cohorts include normal scheduling variation.

| Cold prefill measurement | M3 Pro native ARM64 | Linux AMD EPYC 9B45, native x86-64 | QEMU TCG x86-64 on M3 Pro |
|---|---:|---:|---:|
| Median per request | 82.93 ms | 136.74 ms | 5,480.95 ms |
| Three FFN matrix projections | 87.19% | 67.87% | 84.81% |
| Q/K/V and attention-output matrix projections | 9.03% | 9.76% | 12.00% |
| Quantizing input activations | 1.88% | 16.91% | 1.52% |
| RoPE, attention and K/V processing outside the projections | 0.48% | 0.38% | 0.29% |
| RMS normalization and SwiGLU activation | 1.32% | 4.98% | 1.36% |

Rows describe hardware-counter time inside the forward pass. Matrix entries include signed integer products, reductions, float scale and bias. The RoPE/attention bucket includes head dot products, causal softmax, value mixing and the first-layer diagnostic copy; Q/K/V writes within matrix projections are charged there. The remaining small fraction includes embedding/final norm, residual additions, copies and instrumentation. Tokenization, numerical head and publication are separately timed. The compiled v9 baseline constituted validation and code installation together. The v10 workspace has independent code generation and execution timings in its own report.

The guest/physical Linux median prefill ratio was about **40.1×**, and guest/Mac native about **66.1×**. The Linux benchmark ran as a Linux user-space numerical process inside the experiment-owned container on the allocated x86 CPU. The values include host, compiler and ISA differences; the experiment did not run native and TCG on the same x86 silicon. The reference guest uses a single vCPU with 128-bit SSSE3 matrix kernels. The Mac uses ARM dot instructions, and the Linux test retains the SSSE3 path to match emulation. No hardware-boot or energy claim follows from these timings.

## Reusing causal prefixes

The architecture computes each prompt fresh, so a preceding sequence with the same leading token IDs has identical causal states for that prefix. V10 keeps the existing K/V arrays, final normalized token states, pre-RMS residuals and final-layer gated FFN intermediates between requests. It adds 128 token IDs (512 bytes) plus a small counter and switch. Only the longest identical prefix of the immediately previous successful input is reusable. Every suffix token is recomputed through all 24 layers. The exact final-state and token-state outputs are copied to the caller again. An exact repeated request avoids all transformer matrix operations. The compact/native action head still receives the current observations and makes a fresh decision. Its output is never cached by this optimization.

The last first-layer query, key and residual are diagnostic taps. On a strict truncation of the old prompt, v10 conservatively evaluates the new final token to restore those taps. On extension the old shorter sequence retains no valid suffix beyond its length. Input/length validation happens before altering the cache. A caller switching model weights must clear it; the booted weights are read-only and fixed for the session. `lm_clear_cache()` logically invalidates all saved positions, and `lm_reuse(0)` forces cold inference. Neither is a secure memory erase.

The six requests included an exact repeat, changed numeric operand, strict truncation, re-extension and an unrelated request. Forwarded token counts were 50 cold and 27 after reuse. On QEMU the six-request prefill total fell **27.543 → 16.687 s**, a 39.4% reduction despite a slower initial cold measurement during the reuse run. The exact repeated ten-token request took **0.028 ms** for the forward pass and **3.565 ms** through serial completion including a fresh head call and publication. Changed text “17 ms” reused six tokens and still spent 2.472 s in the suffix. An unrelated prompt hit no cache. On native ARM the median per request fell 82.93 → 41.69 ms. On native x86 it fell 136.74 → 72.45 ms, with a five-pair median whole-trace prefill reduction from 706.62 → 392.07 ms. These are trace-specific savings. Independent requests with no common prefix receive no backbone reduction.

Every native request produced identical tokenizer IDs, typed candidates and native output rows across cold/reuse, ARM, x86 Linux and QEMU. Six digest vectors cover the full per-token hidden, pre-normalization and FFN arrays and the exposed layer-zero residual/query/key. Mac outputs were separately compared element-by-element to the unmodified v9 C implementation. Three invalid-input controls preserve the preceding usable sequence. On a repeated 26-token conditional prompt the same frozen features still produced assignments to **different fields** under two inspected class-priority states. A separate bounded stress test includes full-context repeats, strict truncations, divergent and shorter sequences and compares every element of each retained tensor against the unmodified v9 program.

## Optional matrix-kernel control

The baseline justified trying to share activation loads across four output rows of the existing SSSE3 dot-product kernel. Each row accumulates exactly the same signed integer products. The final row scaling and bias remain unchanged. Two fixed prompts over three alternating-order guest pairs showed an improvement in 5/6 pairs, with median **3.81%** lower prefill (range −1.27% to +4.40%). The complete six-request diagnostic also matched every output. The default v10 path retains the original per-row implementation. Use `-DV10_ROW_BLOCK` to exercise the optional cold control; the study does not demonstrate a physical-kernel benefit. The inspected upstream llm.asm uses different Q8/Q4 packing, quantization scales and an optional multicore kernel. Reusing the existing v9 representation kept the weights and numerical decision path comparable. [Upstream Qwen CPU implementation](https://github.com/alesha-pro/llm.asm/tree/2e5203d79786854dc5388ff23b22050958cd31f4/02-baremetal-os) · [Frozen profiling protocol](PROTOCOL.md) · [Row-block control](ROWBLOCK.md)

## Reproduction

Set `REFLEX_V9_QUANT` to the verified v9 weights/vocabulary directory with `lm_layout.h`, and `REFLEX_V9_DATA` to its restored evidence directory. `REFLEX_V10_PYTHON` should have the repository's v9 research dependencies. From the repository root:

```bash
bash experiments/native_modality_v10/perf/reproduce.sh /tmp/reflex10-fresh-profile
```

This builds the original native model, cold and cached profilers, boots three diagnostic images, compares the full traces, and measures the paired row-block control. Each diagnostic image contains the real original v9 action head. `/stage 30` exposes integer counter components and `/stage 31` exposes numerical digests. Both are read-only diagnostic outputs; the human prompt remains the sole model input. The first seven stage buckets are recorded in clock ticks, and total wall time comes from independent monotonic clocks. Historical records can be audited without another paid run:

```bash
python -m experiments.native_modality_v10.perf.verify \
  --records /path/to/evidence/perf --linux /path/to/evidence/linux
```

To repeat the x86 user-space workload, use `linux_probe.py pack` to prepare a small archive from public research inputs. Extract it into an empty directory on an authorized SSSE3 Linux host. Run `python3 experiments/native_modality_v10/perf/linux_probe.py run --root . --image /path/to/reflex-v9.elf --out /tmp/measurements` there. It verifies the complete public ELF and both extracted tensor-file digests, builds with GCC or Clang using its C library, alternates five cold/warm runs, checks all emitted rows and diagnostic digests, and saves raw records. It uses no GPU, KVM, Python numerical packages or external model service.
