# Native computational ABI v0 — experiment report

**Five complete applications ran from saved numerical command streams.** Arkanoid, Flappy Bird, Snake, falling sand and Mandelbrot produced matching framebuffer hashes in the released Zero-App OS and an assembler-free Ring-3 guest. A persistent kernel also changed a running game's state and code and restored a previous version. The released model generated two working games in six GPU attempts. Both successful sources were exact training examples. This experiment establishes a text-free execution path. Learning to generate its numerical commands remains the next experiment.

## Starting point and provenance

The original Reflex used frozen Qwen2.5-Coder and an instruction codebook with RV32I state feedback, reporting 34/41 evaluation tasks. The weight-space experiments used small controlled computational tasks. The Neural Compute Machine reached 5.03% closed-loop test success with register attention. Cross-representation distillation reported zero held-out composition successes. Neural dataflow execution raised three-seed test success from 2.26% with categorical selection to 14.76% with pointers, with zero held-out composition success. These results motivated typed object references and adaptation of a pretrained program constructor. This branch starts at the existing dataflow experiment commit `0205d1e`. [Original evaluation](../../README.md) · [Weight-space results](../weight_space/results/) · [Compute machine](../neural_compute_machine/REPORT.md) · [Distillation](../cross_representation_distillation/REPORT.md) · [Dataflow](../neural_dataflow_execution/REPORT.md)

The pinned upstream repository contains a NASM kernel, a single-pass x86 microassembler with rel32 fixups, an AVX2/FMA inference engine, keyboard input, framebuffer graphics, Ring-3 mappings, an APIC watchdog and exception recovery. The model pipeline builds a prompt, generates uasm, assembles it into a code buffer and invokes the frame sandbox. Its repair path can ask for bounded line patches after faults. The menu also contains preset code, including a direct Golden Arkanoid path. Our two successful generations came from the checkpoint's free-text inference path. [Pinned upstream source and MIT license](https://github.com/alesha-pro/llm.asm/tree/31ec3af03ce17c3179488357e24adcf0b3db738e/06-zero-app-os)

The public, ungated model release contains a merged 2,516,756,480-parameter BF16 checkpoint, Q8 GGUF and Q8 NVDIMM representations, tokenizer, kernel ELF and ISO. It declares Apache-2.0. Upstream describes SFT, 120 GRPO steps using live QEMU oracles, and an arcade training pass. It reports 56.2% held-out compilation at GRPO step 90 and 24.7% validation pass@6 over 73 prompts. The public training YAML refers to local dataset and adapter paths. The original complete held-out corpus and those intermediate checkpoints were unavailable in the pinned distributions. Our six-prompt evaluation has a different denominator and uses greedy, one-shot generation. [Model card and files](https://huggingface.co/alesha-pro/I-Deleted-Linux-ZeroApp-2B/tree/e3dd18c9f97bda59264b8b9010fb4e5d3d2e6ede) · [Training and evaluation scripts](https://github.com/alesha-pro/llm.asm/tree/31ec3af03ce17c3179488357e24adcf0b3db738e/06-zero-app-os/train)

## Actual model baseline

One RunPod RTX PRO 4500 Blackwell ran the pinned BF16 model with PyTorch 2.8.0+cu128 and Transformers 5.24.1. We used the upstream short system prompt and raw completion format, a 2,048-token cap and greedy decoding. Each raw completion, including incomplete lines, is retained. The official assembler and released OS evaluated the extracted sources. The emulator used a clean state for each input tape. Positive functional results also required independent gameplay checks.

| Request | Cohort | Output tokens incl. stop | GPU generation | Upstream assembly | Observed behavior |
|---|---|---:|---:|---|---|
| Arkanoid | Demo | 1,244 | 36.26 s | 177 instructions, 755 B | Removed a brick and bounced on a paddle hit |
| Flappy Bird | Demo | 1,596 | 45.52 s | 230 instructions, 1,074 B | Flap, gravity, scrolling and reset passed |
| Snow with wind and blizzard | Upstream demo prompt | 2,048 | 57.53 s | Invalid operand, line 188 | Zero frames |
| Brick breaker with moving paddle | Paraphrase | 2,048 | 58.78 s | Invalid operand, line 188 | Zero frames |
| Action-controlled red/blue screen | Unfamiliar | 2,048 | 58.03 s | Invalid operand, line 188 | Zero frames |
| Persistent white bar | Unfamiliar | 2,048 | 58.12 s | Invalid operand, line 188 | Zero frames |

**Assembly 2/6, execution 2/6, task checks 2/6.** Both successful programs responded to input. All four failures emitted 184 immediate arena stores and ended mid-instruction at the cap. A token budget increase would be a different experiment. The upstream training-data builder explicitly pairs the two successful prompts with the exact emitted sources. The six cases provide no positive evidence of unfamiliar application construction. [All raw attempts](results/generations/) · [Actual guest diagnostics](results/qemu_generated.json) · [Upstream training mappings](https://github.com/alesha-pro/llm.asm/blob/31ec3af03ce17c3179488357e24adcf0b3db738e/06-zero-app-os/scripts/build_v21_arcade_dataset.py)

The GPU generated 11,032 tokens in 314.24 seconds, an aggregate 35.11 tokens/s. Loading the staged model took 6.21 seconds. Final token-to-text decoding took 0.52–0.63 ms per output. Timing of generation includes GPU synchronization and retrieving the output IDs on the Pod. Artifact transport was measured separately: a new SSH/SCP session transferred the six JSON files, 155,776 bytes, in 3.43 seconds. Model downloads and Pod startup were outside generation timing.

We also booted the unchanged 115,160-byte release kernel with its 2,684,620,800-byte Q8 NVDIMM under x86 QEMU TCG on Linux. It recognized the weights, reported two active AVX2 vCPUs and entered generation for `gentest arkanoid`. This path did not finish within the 90-second wall limit. The completed applications above used CUDA generation followed by the actual upstream assembler and runtime. [Original Q8 probe transcript](results/linux/q8-boot.json)

## Binary construction and execution

A RABI stream contains a version, block definitions, typed x86 instruction/operand symbols, stable region and block handles, and COMMIT. The Rust decoder validates numeric operands, emits machine bytes and resolves branch displacements. The offline converter is used for migration. The execution path consumes saved bytes directly. A numerical model adapter can subtract 130560 from a computational output ID and dispatch the resulting symbol without decoding text. Tests also constructed a program directly from integer IDs. The persistent control protocol separately carries program identities, state grants, version checks, observations and atomic edits. [Wire specification](ABI.md) · [Control specification](KERNEL.md)

| Published app | Source bytes | Source tokens | ABI symbols | ABI commands | ABI bytes | Uasm instructions | Reflex image bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arkanoid | 2,344 | 1,242 | 824 | 205 | 1,654 | 177 | 757 |
| Falling sand | 1,651 | 921 | 600 | 140 | 1,206 | 117 | 554 |
| Flappy Bird | 3,044 | 1,594 | 1,006 | 253 | 2,018 | 230 | 1,076 |
| Mandelbrot | 885 | 450 | 295 | 77 | 596 | 63 | 269 |
| Snake | 2,114 | 1,138 | 778 | 169 | 1,562 | 148 | 683 |

The five bodies use **3,503 native symbols versus 5,345 source tokens**, 34.5% fewer target positions under these specific encodings. Each native symbol occupies two wire bytes. Source token counts exclude the output fence and EOS. Commands count instructions, block definitions and COMMIT. The compiler counts the implicit yield as an additional instruction. Its five images match every byte returned by uasm and append the two-byte UD2 guard that upstream places outside its reported length. Native-output generation latency remains unknown. [Per-program measurements](results/metrics.json)

### Behavior, input and isolation

Two distinct eight-frame tapes are checked for every game. All ten app/tape combinations matched first and last framebuffer hashes, frame counts and termination in the released guest and the binary Ring-3 guest. The differential suite separately compared full arena contents, pixels, terminal status, general registers and flags after every sampled frame under the same Unicorn CPU. Seeded and randomized instruction tests exercised values, register selection, memory and control flow. [Released guest](results/qemu_golden.json) · [Binary guest](results/qemu_binary_guest.json) · [Differential tests](tests/test_diff.py)

| Application | Independent functional evidence |
|---|---|
| Arkanoid | Seeded trajectories removed one of 50 bricks. A paddle hit reversed vertical velocity and a miss preserved its sign. |
| Flappy Bird | A new press, a held press and release produced the expected distinct velocities. The run returned to the starting game state after collision. |
| Snake | Ate food and grew from four to five segments. Reaching the wall ended the game on frame 79, counting from zero. |
| Falling sand | Arrow input moved the brush. A deposited grain descended to row 59 and settled. |
| Mandelbrot | All 76,800 pixels across four panned views matched a separate fixed-point escape-time implementation. |

The tests executed both pipelines for these scenarios. The interactive sources, binaries and rendered screenshots are saved per application. [Mechanics traces](results/mechanics.json) · [Application artifacts](artifacts/)

The kernel maps RX code, read-only ABI metadata and RW/NX data, framebuffer and stack. Its software frame backend enforces allocation bounds, a fuel limit, wall timeout and a bounded worker process. Numeric control requests require the program capability and the current revision for mutation. SQLite commits code, state, revision and undo together. Malformed commands, invalid handles, forbidden data writes, quota exhaustion, execution faults, concurrent mutations and aborts are covered by tests. The standalone VM uses guest page protections, Ring 3, an APIC watchdog and a host deadline. Its final framebuffer page has padding. The trusted local account owns the store and emulator. [Kernel limits and trust assumptions](KERNEL.md) · [VM boundary](reference/guest/README.md)

### Persistent modification

The Flappy Bird demonstration gave the caller write access to one four-byte velocity field. After an initial velocity of 23, a write of 128 yielded 151 on the next frame. Patching gravity block 5 yielded 530 on the next tested step. Undo restored the previous program and state, giving 174 on replay and a different framebuffer hash. A well-formed replacement that executed UD2 was rejected during a speculative frame. The subsequent action input still yielded −525. The editable unit is one block. The encoder relinks the program when committing it. The terminal also reopened a saved capability from a fresh process. [Control sequence, revisions and hashes](results/control.json)

## Performance and memory

On the Pod's AMD EPYC 7713, **native construction** took a median of **48.84 µs for uasm** and **22.12 µs for RABI** across the five application medians. Each median uses 31 samples after one warm-up. Uasm ran as trusted pinned native assembler code on the five fixed fixtures. The Rust value includes numerical decoding, encoding and relocation. The uasm call includes the Python FFI crossing and reuses a loaded routine. Rust reports internal timings from fresh CLI processes. Startup and file I/O are excluded from both figures. The measurement compares complete construction implementations and cannot isolate a text-parsing effect. [Raw native construction samples](results/linux/native-construction.json)

On the M3 Pro, the five-app medians were 0.406 ms for offline conversion, 7.04 µs for Rust decoding, 5.04 µs for instruction encoding, 0.625 µs for linking and 4.33 ms for the whole Rust CLI invocation. The original uasm parser, encoder and linker together took 6.32 ms under x86 Unicorn emulation, after 0.169 ms of emulator setup. Uasm interleaves parsing and emission, so separate original-stage timings are unavailable. The same-backend idle first-frame medians were 5.38 ms for original images and 5.78 ms for ABI images. Median frame times across the eight-frame idle tape were 5.35 and 5.27 ms, respectively. All include creating an emulated CPU and copying frame state. The workload and executed machine bodies are equivalent. [Mac benchmark](results/metrics.json) · [Linux benchmark](results/linux/results/metrics.json)

In the diskless binary VM the median TCG boot took 97.81 ms over ten launches. One VM ran all eight frames of its tape without model calls. Neither machine provided an accessible x86 KVM device. QEMU TCG and Unicorn timings measure emulated execution. Native **application** throughput and real-time input latency on physical hardware remain unmeasured.

For a matched first Flappy Bird frame, Mac medians over five trials were 6.98 ms in-process, 58.72 ms using a fresh isolated worker, and 63.18 ms through the worker and durable kernel. In the recorded edit sequence, a state write took 0.737 ms, a validated block commit took 64.14 ms, and rollback took 0.844 ms. The worker's startup dominates this implementation's frame budget. One initialized SQLite program occupied 430,080 bytes after its first frame. [Raw control timings](results/control.json)

A separate 45-process measurement compared five games, three arms and three repetitions. Median parent peak RSS after one frame was 28,557,312 bytes with original construction, 28,835,840 bytes with binary construction and 28,491,776 bytes for precompiled replay. The Rust encoder child had a separate median peak of 1,966,080 bytes. Child and parent peaks need not coincide. [Memory measurements](results/memory.json)

## Dataset, tests and status

Of 15 inputs, 11 have verified paired representations. Five are published examples, four are hand-authored fixtures, and two are fresh GPU generations duplicating the published game targets. The other four GPU outputs are retained as failed attempts. Exact machine/stream duplicates and closely related templates are grouped across splits. The split sizes are **7 train, 1 validation, 1 test and 2 held-out-family**, spanning nine distinct executable programs overall. The two held-out fixtures are Mandelbrot and a hand-authored input-edge indicator. Only the latter is independent of the upstream release by construction. The Mac and Linux independently produced the same manifest SHA-256, `b8258562600bb136eb5a9b53228451a6ff7eea3c05dd0c1c182b962ba85e21d3`. [Manifest](dataset/manifest.jsonl) · [Duplicate and split audit](dataset/STATS.json)

The full local reproduction passed **90 pytest tests and 31 subtests**, plus the two whole-guest comparisons, mechanics replays, control demonstration, PNG comparison and manifest comparison. The RunPod Linux replay passed **84 tests and 31 subtests** before the six extended mechanics regressions were added locally. An initial Linux transfer included AppleDouble sidecar files matching the fixture glob and produced six test failures. Rebuilding the archive without macOS metadata fixed the packaging error. [Mac test output](results/tests.txt) · [Linux test output](results/linux/results/tests.txt) · [Reproduction script](reproduce.sh)

One experiment-owned Pod ran for approximately 20 minutes 52 seconds at $0.72/hour. Estimated compute plus temporary disk was **$0.252** against the approved $2 cap. The cheaper advertised GPUs could not be placed. The Pod was deleted after copying the outputs. RunPod subsequently listed zero Pods and zero network or global volumes. The per-Pod billing API had posted no invoice rows at shutdown. [Infrastructure record](results/infrastructure.json) · [RunPod disk pricing](https://docs.runpod.io/pods/pricing)

The next milestone is a supervised comparison on newly verified, family-separated applications. Start with a profiled 100-step LoRA pilot, train the new input and output rows along with attention adapters, and compare the unchanged assembly model, raw byte IDs, typed ABI IDs and typed IDs with dynamic pointer selection. The proposed 1–2 GPU-hour pilot would cost $0.22–$1.44 at the inspected rates, before storage. Collect a larger independent corpus before drawing a generalization conclusion. Follow with execution-grounded training only after independent behavior and resource-use measurements support it. No model adaptation or reinforcement learning was run in this milestone. [Training plan and cost assumptions](TRAINING.md)
