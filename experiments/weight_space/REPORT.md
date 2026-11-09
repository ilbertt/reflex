# Weight-Space Programming for Neural Syscall Control

## Executive summary

I implemented and ran a standalone RV32I syscall-control experiment on the
specified M3 Pro. A 7,597-parameter ReLU controller was (a) trained from random
initialization, (b) constructed directly in weight space with no gradients, and
(c) initialized with those programmed weights and then trained. The benchmark
executes real RV32I instructions in Reflex's Unicorn wrapper and intercepts only
`ecall` to provide deterministic in-memory `read`, `write`, `close`, and `exit`
services.

The directly programmed controller achieved **100% closed-loop success on 128
held-out test and 128 OOD scenarios with zero training examples**. A randomly
initialized controller trained on the full dataset also reached 100% on both, so
there was no full-data advantage. With only 16 training scenarios, however, the
baseline obtained **44.27% ± 6.51 OOD success**, versus **98.44% ± 0.00** for the
trained hybrid. At 64 scenarios the corresponding numbers were 96.35% and 100%.

A separate baseline trained without partial-write recovery failed all 32
held-out partial-write scenarios. A direct 12-unit circuit graft repaired all
32 and preserved all 124 unrelated regression scenarios. Development-only
fine-tuning also repaired all 32 but preserved only **40.32%** of unrelated
scenarios. A same-support, same-L2 random patch repaired none and destroyed all
regression successes. This supports localized repair **for this deliberately
modular architecture**, not arbitrary dense networks.

A deterministic implementation of the same protocol also achieves 100%. No
practical advantage over deterministic protocol code was demonstrated.

## 1. Research question and sources

The question was whether explicitly programming machine semantics into network
weights improves generalization, initialization, and repairability relative to
comparable supervised controllers.

The design follows the weight-space programming framing in Takehi et al.,
“Sparks of Weight-Space Programming”: construct interpretable circuits and make
localized edits without gradient descent. In particular, the experiment uses
the blog's distinction between reasoning about weights and disguising ordinary
optimization as weight editing.

The supplied arXiv URL, <https://arxiv.org/pdf/2609.12303>, resolves to
**“Breaking the Token Ceiling: Distilling Smaller, Stronger Byte Models”** by
Marathe et al. It concerns byte/token language-model distillation, not
weight-space programming or machine control. I inspected its abstract, methods,
and topic and found no relevant evidence for H1–H3; it is not cited as support
for the present results.

I also inspected Reflex's README, model card, `riscv.py`, `model.py`, `train.py`,
program verifier, corpus loader, and current evaluation code. Reused components
are the Unicorn `Rv32i` wrapper and the RV32I encoders. The existing frozen
backbone, JEPA codebook, adapters, and commands were not changed.

## 2. Reproducibility and hardware

- Git commit: `9f0657299457e3d0985efee8c95eff6d125f6e53`
- Machine: Apple M3 Pro, 18 GB unified memory, arm64
- OS: macOS 26.6.2
- Python 3.12.13; PyTorch 2.4.1; MPS available and used
- Unicorn 2.1.4; NumPy 2.5.4
- No Qwen checkpoint, CUDA device, host filesystem service, or network service
  was used by the experiment
- Seeds: 0, 1, 2 for trained comparisons; fixed split and repair-control seeds

The root project's pinned CUDA-only PyTorch source could not install on macOS.
The experiment therefore uses `experiments/weight_space/.venv` and its own
pinned requirements without modifying root dependencies. Exact commands are in
[README.md](README.md) and [reproduce.sh](reproduce.sh).

## 3. Track A: deterministic syscall benchmark

### 3.1 Environment and protocol

Preserved inputs live in non-ABI registers `x20–x23`: fd, buffer pointer,
length, and requested exit code. Other registers and memory are randomized
deterministically. The controller must emit instructions to:

1. copy fd/buffer/length into `a0/a1/a2`;
2. set `a7` to Linux RISC-V `read=63`, `write=64`, `close=56`, or `exit=93`;
3. execute `ecall`;
4. handle the returned value;
5. retry `EINTR` for read/write;
6. after a partial write, add the result to the preserved pointer, subtract it
   from the remaining count, restore arguments, and write the remainder;
7. exit 0 after successful handling or 1 after terminal errors.

Close is not retried after `EINTR`; it follows the terminal-error path. Read
short counts are successful returns, while partial writes require recovery.
Only a real `ecall` triggers the sandbox service. No helper performs argument
preparation or recovery for the controller.

The action vocabulary contains 13 structured actions, each deterministically
assembled using Reflex's encoders: argument copies, four syscall-number setups,
`ecall`, success/failure exit setup, pointer `ADD`, and count `SUB`. Structured
decoding makes emitted encodings legal by construction; illegal memory/control
behavior can still make execution fail.

### 3.2 Features

The shared 65-feature input contains:

- 16 PC instruction-slot one-hots;
- four desired-operation one-hots;
- five execution-status one-hots: none/success/partial/EINTR/error;
- all 32 live registers, scaled from uint32;
- scaled signed previous result;
- four buffer bytes, buffer validity, fetched word, and halted flag.

There is no protocol-phase label. Nevertheless, PC-slot and status features are
strong inductive biases and make this benchmark substantially easier than raw
Reflex control. This limitation matters when interpreting generalization.

### 3.3 Data and independent verification

| Split | Scenarios | Verified steps | Argument domain |
|---|---:|---:|---|
| Train | 320 | 2,174 | fd 0/1/3/99; lengths 1/2/4/8/16; train pointers |
| Validation | 96 | 636 | same domain, disjoint scenarios/seeds |
| Test | 128 | 851 | same domain, held-out scenarios/seeds |
| OOD | 128 | 872 | fd 2/4/7/99; lengths 3/5/31/63/257; disjoint pointers |

Every reference action was executed in Unicorn. Final service returns, written
byte counts, close state, and exit code were independently checked; a trace was
accepted only if its end-to-end outcome was correct. Split hashes are in
`results/data/manifest.json`. OOD includes unseen argument values, pointers,
random register/memory contents, and outcome/argument combinations. It does
**not** include new syscall semantics or arbitrary new protocols.

## 4. Controllers and direct weight programming

All primary neural conditions use exactly:

```
65 features → Linear(65,96) → ReLU → Linear(96,13) → structured RV32I action
```

This is 7,597 parameters, below the 1–10M target. The direct programmer first
zeros every tensor and then assigns 67 hidden units. For a rule with required
one-hot conditions \(c_1,\ldots,c_n\), a unit computes

\[
h = \max(0, c_1 + \cdots + c_n - n + 1).
\]

Thus \(h=1\) exactly when all conditions hold and zero if any is absent. Output
weights of +8 connect the detector to its action; output biases are -1. No data,
loss, optimizer, backpropagation, or gradient-derived statistic is used.
`programming_rules()` documents every module, and tests enumerate all 67 units.
Neural evaluation calls only matrix multiplication/ReLU/argmax; it never calls
the reference rule dispatcher.

The resulting checkpoint has 332 nonzero parameters (**95.63% sparse**). The
remaining unused units provide capacity for supervised learning and repair.
This sparsity and semantic addressing are architectural choices, not a generic
property of weight-space programming.

### Comparable training

Baseline and hybrid use identical architectures, datasets, AdamW settings
(LR 0.003, weight decay 0.0001), batch size 64, 30 epochs, and evaluation sets.
The full run consumes 65,220 example presentations in 1,020 updates. The hybrid
starts from a clone of the directly programmed weights and then all parameters
are trainable. Controls include an untrained random network and the deterministic
reference implementation.

## 5. Primary measured results

### 5.1 Full-data and OOD comparison

Values for trained models are means over three seeds. All standard deviations
in this table are zero.

| Controller | Training scenarios | Test action acc. | Test task success | OOD action acc. | OOD task success | OOD recovery |
|---|---:|---:|---:|---:|---:|---:|
| Random, untrained | 0 | 11.40% | 0% | 13.53% | 0% | 0% |
| Baseline | 320 | 100% | 100% | 100% | 100% | 100% |
| **Programmed, no gradients** | **0** | **100%** | **100%** | **100%** | **100%** | **100%** |
| Hybrid, after training | 320 | 100% | 100% | 100% | 100% | 100% |
| Deterministic reference | 0 | N/A | 100% | N/A | 100% | 100% |

Protocol correctness—the exact required syscall-number invocation sequence—is
also 100% for every successful trained/programmed/deterministic condition.
Their structured illegal-instruction/execution-fault rate is 0%. The random
control has 0% task success and a 0.10% OOD execution-fault rate; its emitted
structured words are still legal RV32I/ECALL actions.

**H1 is not supported as a full-data superiority claim.** The programmed model
generalizes to these OOD machine states, but so does the equivalent baseline
trained on the same full small dataset. The programmed model's unique measured
advantage is that it needs no examples.

### 5.2 Data efficiency and learning curves

| Training scenarios | Baseline OOD success | Hybrid OOD success | Baseline OOD action acc. | Hybrid OOD action acc. |
|---:|---:|---:|---:|---:|
| 16 | 44.27% ± 6.51 | **98.44% ± 0.00** | 81.15% ± 1.17 | **99.77% ± 0.00** |
| 64 | 96.35% ± 0.45 | **100% ± 0.00** | 99.31% ± 0.23 | **100% ± 0.00** |
| 320 | 100% ± 0.00 | 100% ± 0.00 | 100% ± 0.00 | 100% ± 0.00 |

At initialization, hybrid validation action accuracy is 100% at zero updates.
The random full-data baseline first reaches 100% validation accuracy at epoch 6
for seeds 0/2 and epoch 7 for seed 1: **204–238 updates or 13,044–15,218 consumed
examples**. Hybrid training does not improve its final ceiling. With 16 scenarios
it actually reduces OOD success from the un-trained programmed model's 100% to
98.44%, a small but real negative training effect.

![Learning curves](results/learning_curves.png)

![Data efficiency](results/data_efficiency.png)

**H2 is supported within this benchmark for sample and optimization efficiency**,
but not for final full-data performance. The zero-shot result is partly a test
of correctly hand-encoded behavior; OOD argument results are the generalization
test. The two must not be conflated.

## 6. Phase 4: direct weight-space repair

### 6.1 Failure construction and diagnosis

A separate seed-0 baseline was trained for 30 epochs with every partial-write
trace excluded (1,940 remaining steps). It retained 100% unrelated test success
but failed a dedicated development cohort of 24 partial-write scenarios. The
development-only diagnosis saved each input trajectory's expected/predicted
action, logits, 96 hidden activations, and execution events in
`results/repair/failures.json`.

A concrete failure begins correctly through the first `write(64)` and receives a
partial return of 4. At PC slot 5 it should emit `advance_buf` (`ADD`) but emits
`copy_a0_fd`; at slot 6 it should emit `reduce_len` (`SUB`) but emits
`set_a7_write`. It then issues a second write without adjusting pointer/count.
The final exit is 0, but independent verification rejects the run because the
wrong number of bytes was written.

Relevant matrix inspection showed the partial-status input column had L2 norm
0.763, versus 2.11–2.86 for the other status columns; PC slots 11–13 had no
training support. The hypothesis was therefore a missing, localized protocol
circuit rather than globally incorrect behavior.

### 6.2 Patch construction

Without gradients, the patch overwrites the last 12 hidden units and their
output columns with exact PC/write/status conjunctions: six units for partial
write recovery and six for success/error exit after recovery. Active units add
+32 to the target logit and -32 to competing logits, suppressing arbitrary
existing predictions only in those exact contexts. Test outcomes were not used
to select the edit. Held-out evaluation uses 32 new scenarios with disjoint fd,
pointer, and length domains; regression uses the other 124 primary test cases.

| Model | Development recovery (24) | Held-out recovery (32) | Held-out failure action acc. | Unrelated regression (124) |
|---|---:|---:|---:|---:|
| Original | 0% | 0% | 50.00% | 100% |
| **Direct patch** | **100%** | **100%** | **100%** | **100%** |
| Random patch control | 0% | 0% | 7.59% | 0% |
| Development-only fine-tune | 100% | 100% | 100% | 40.32% |

The direct edit changes **948 / 7,597 parameters (12.48%)**: 780 input weights,
12 biases, and 156 output weights. Its L2 magnitude is 398.831 and maximum
absolute change 32.482. The negative control uses exactly the same 948-element
support and L2 magnitude (398.831) with random directions. Fine-tuning consumes
10,080 development-example presentations over 30 epochs and takes 0.425 s.

![Repair comparison](results/repair.png)

**H3 is supported for this narrow, modular repair.** It is not evidence that a
similarly transparent patch can be found in an arbitrary trained dense network.
The large logit weights and reserved-unit architecture are deliberate enablers.
The catastrophic random and fine-tuning controls are meaningful negative
results, not evidence that all fine-tuning must fail.

## 7. Track B: RV32I composition

The secondary benchmark covers ADDI, ADD, SUB, LUI, LW, SW, BEQ, and BNE. It
uses 512 training, 128 unseen-validation, and 256 OOD specifications. Training
and OOD have disjoint register-parity combinations; OOD also uses larger signed
immediates and full-range branch offsets. All reference words were executed in
Unicorn. Structured outputs assemble operation, three register fields, and 20
immediate bits into a complete 32-bit word. Signed truncation, modulo encoding,
and branch offsets are preserved.

The codebook head has 86,272 parameters and one row per training word. The
structured head has 36,220 parameters; these secondary models are therefore not
parameter-matched, unlike Track A. Both trained for 100 epochs on three seeds.

| Decoder | Seen training words | Unseen validation words | OOD exact-word accuracy |
|---|---:|---:|---:|
| Whole-instruction codebook | 100% | 1.56% ± 0.00 | 0% ± 0.00 |
| Structured fields/bits | 100% | **91.41% ± 0.65** | **34.24% ± 0.81** |

OOD per-operation structured accuracy reveals the limitation: ADD 97.92%, SUB
96.88%, but LUI 0%, ADDI 11.46%, LW 20.83%, SW 23.96%, BEQ 10.42%, and BNE 12.50%.
Register composition transfers well; immediate bit patterns outside the training
range do not. Both decoders have 0% illegal-instruction rate, but only structured
decoding can emit unseen words at all.

![Track B](results/track_b.png)

This supports replacing or augmenting a closed codebook with structured fields,
but does not show that bit heads solve immediate generalization.

## 8. Compute, memory, and latency

These are measured values, not extrapolations. RSS is process peak from
`resource.getrusage`; independent processes have different peaks.

| Operation | Device | Measured cost | Peak RSS |
|---|---|---:|---:|
| Programmed construction | MPS | 0.0060 s | 230 MiB |
| Full baseline training, mean over seeds | MPS | 3.19 s | 313 MiB mean; 333 MiB max |
| Full hybrid training, mean over seeds | MPS | 2.10 s | 304 MiB |
| Track B, all six 100-epoch runs | MPS | 18.06 s total | 368 MiB |
| Repair development fine-tune only | MPS | 0.425 s | 3,822 MiB (3.73 GiB) for whole repair process |

Single-example MPS inference latency was 77.47 µs programmed, 77.55 µs baseline
(mean), and 85.06 µs hybrid (mean). Batch-256 throughput was approximately
2.84–3.07 million decisions/s; this measures the neural head only, not Unicorn.
The deterministic reference took 341 µs per complete OOD scenario including
emulation, which is not directly comparable to a single neural forward pass.
Peak measured process memory remained below 12 GB. The repair process's
multi-GB MPS allocator footprint, despite tiny tensors, is a warning against
estimating memory from parameter count alone.

Checkpoints are under `checkpoints/`; full configurations, per-seed values,
histories, hardware, hashes, and raw metrics are under `results/metrics.json`.

## 9. Limitations and interpretation

1. **The primary benchmark is easy by design.** Explicit PC and status one-hots
   closely match the programmed rule structure. Full-data baseline parity is a
   ceiling result, not evidence that learning generally matches programming.
2. **Generalization is narrow.** OOD changes values, pointers, random state, and
   combinations, not syscall semantics, instruction vocabulary, or protocol
   topology. No evidence supports zero-shot discovery of an unknown OS service.
3. **Programmability depends on reserved, semantically addressable units.** The
   repair's clean regression preservation follows from exact zero-off-context
   detectors. A dense distributed controller may not have this property.
4. **The action decoder is still a restricted action vocabulary.** It can compose
   pointer/count arithmetic and instructions unseen as whole words, but only 13
   action templates are available in Track A.
5. **Repair scale is small.** There are 24 development and 32 held-out failure
   scenarios, one original repair seed, and one random-patch seed.
6. **Track B immediate generalization is poor.** Its positive OOD average is
   driven mostly by ADD/SUB. Secondary model capacities are not matched.
7. **Timing is noisy and head-only.** No statistical timing benchmark or total
   energy measurement was attempted.
8. **No natural-language understanding was tested.** Optional Qwen0.5B
   integration was skipped after the standalone experiments to avoid sacrificing
   the completed controlled comparisons. A future frozen prompt embedding could
   be concatenated with live state features; a static embedding alone cannot
   adapt to evolving CPU state.

## 10. Final assessment

### 1. Can a useful syscall controller be directly programmed into neural weights?

**Yes, for a small fixed protocol and an architecture designed for it.** The
7,597-parameter network executes all four services, retries, recovery, and exit
paths with 100% test/OOD success and no training. This is a compiled neural FSM,
not general-purpose OS control.

### 2. Does it generalize beyond explicitly encoded examples?

**Yes to unseen machine values and combinations; no demonstrated generalization
to new semantics.** It succeeded on 128/128 OOD scenarios. Track B shows a much
harder boundary: structured register composition transfers, while unfamiliar
immediate bit ranges mostly fail.

### 3. Does weight-programmed initialization improve learning?

**It improves sample and step efficiency in this benchmark, not final full-data
accuracy.** The hybrid starts at 100% validation accuracy versus the baseline's
204–238 updates to reach it. At 16 scenarios, hybrid OOD success is 98.44% versus
44.27%. At full data, both are 100%, and low-data training slightly damages the
programmed model.

### 4. Can direct weight edits repair existing failures?

**Yes in the tested modular case.** The direct patch moves held-out recovery from
0/32 to 32/32 with 124/124 regression preservation. The evidence does not justify
claiming similar repairability for arbitrary dense weights.

### 5. Does any improvement survive comparison with simple deterministic baselines?

**No practical performance advantage was demonstrated.** The deterministic
reference also achieves 100%, is simpler, and is easier to verify. Neural weight
programming wins only against the low-data neural baseline and development-only
fine-tuning repair baseline.

### 6. How much does the approach depend on architecture choices?

**Almost completely in this experiment.** One-hot PC/op/status features, ReLU
conjunctions, sparse rule units, and reserved repair units make the result
possible. Track B further shows that output factorization determines whether
unseen instructions are representable.

### 7. Is the result promising enough to integrate into the main Reflex architecture?

**Not as a replacement for the main learned controller.** There is no evidence of
language-conditioned general program synthesis or advantage over deterministic
protocol code. A bounded next step could add a structured RV32I field decoder to
remove the closed-codebook limitation, while keeping the existing codebook path
for error correction. Programmed syscall circuits should remain an optional,
verified adapter rather than a core dependency.

### 8. What is the smallest next experiment that could falsify the broader hypothesis?

Use the same raw-register/live-memory interface but **remove PC-slot and status
one-hots, relocate programs, and require interleaved read/write sequences not
present during construction**. Program a small recurrent controller from those
raw features and compare it with identical supervised and deterministic models
across three seeds. If direct weights cannot preserve protocol behavior under
relocation/interleaving, or require re-encoding each sequence, the broader claim
of architecture-independent, compositional weight programming is falsified for
this controller family.

## Hypothesis verdict

- **H1:** Not supported as a general/full-data advantage; supported only for
  zero-shot and low-data OOD performance in this engineered architecture.
- **H2:** Supported for sample/optimization efficiency, with final-performance
  parity and a small low-data training degradation.
- **H3:** Supported for one narrow, reproducible modular failure; generality is
  unestablished.
