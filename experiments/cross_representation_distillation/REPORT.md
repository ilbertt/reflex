# Experiment 5: Cross-Representation Distillation

## Executive summary

I implemented and ran a controlled study of frozen
`Qwen/Qwen2.5-Coder-0.5B-Instruct` representations for direct NCM action control.
The study reused Experiment 4's verified VM, register-attention decoder,
algorithmic traces, and RV32I backend. Fifteen primary runs compared scratch,
static, token-level, latent-plan, and program-plan-distilled controllers over three
seeds. Additional random/shuffled controls, low-data runs, a same-backbone
text-to-assembly baseline, latent diagnostics, and device/lowering checks are
reported below.

**The primary algorithm-transfer hypotheses were not supported.** Scratch reached
**3.82% ± 1.67 test execution success** and **3.39% ± 0.69 OOD success**. Static,
token, and latent conditions reached 3.47%, 3.65%, and 3.30% test success,
respectively; program-plan distillation reached 2.95%. No task-only direct model
solved any of the 192 held-out-composition rollouts per condition (64 tasks × three
seeds). Token-level conditioning improved operation accuracy to 97.84% but not
closed-loop success. Plan distillation made paired teacher/student representations
similar without improving execution and reduced OOD success to 1.65%.

The clearest positive measurement is **inference efficiency**, not algorithm
acquisition. On the same 90-task cohort, zero-shot Qwen text-to-NCM-assembly solved
3/90 tasks and took 28.03 s/task with 328.1 generated tokens/backbone passes.
Direct controllers took about 10–14 ms/task with cached representations and no
backbone passes in the execution loop. This comparison is confounded: direct
controllers received supervised action training, whereas the text baseline was
zero-shot on a custom ISA. It is not evidence that native neural computation
generally outperforms text-mediated computation.

Failure analysis localizes the immediate bottleneck more precisely than action
accuracy alone. Operation accuracy was already 96.47–97.84%, while mean first
reference-trajectory divergence occurred around action one. In the retained
family-diverse failure traces, **96.5–100% of first mismatches had the correct
operation but wrong register/immediate fields**. Premature incorrect HALT was
common. Pretrained task representations did not fix live state/ABI grounding,
long-horizon credit assignment, or stage composition.

## 1. Research questions and falsifiable hypotheses

The experiment asked whether algorithmic information in pretrained code-model
hidden states can be transferred to a native, non-textual execution policy.

| Hypothesis | Measurement and verdict |
|---|---|
| **H1: Pretrained hidden states improve execution over scratch.** | Not supported. B/C did not significantly exceed A in test or OOD execution. Paired intervals include zero; means are slightly below A. |
| **H2: Persistent learned plans improve long-horizon execution over static conditioning.** | Not supported. D's longer-horizon OOD success was 1.56% ± 1.56 versus 0.52% ± 0.90 for B and 1.04% ± 0.90 for A, only one additional success relative to A across three runs. D was worse overall. |
| **H3: Verified teacher-program distillation helps a task-only student.** | Not supported for execution. E matched teacher plans during training but had lower test/OOD success than D and A. |
| **H4: Pretrained direct control generalizes to unseen algorithm compositions.** | Falsified in this benchmark: 0% for every A–E seed and for text-to-code on its 9-task composition cohort. |
| **H5: The learned policy can execute without textual intermediate programs.** | Supported operationally. Every A–E rollout directly decoded structured actions and executed them. No text program was generated or parsed. This does not imply high success. |
| **H6: Direct action offers an accuracy/generalization/efficiency advantage over text-to-code.** | Large measured warm-inference latency/pass advantage; no credible general correctness advantage. Comparison training regimes differ, so the efficiency result is narrow. |

Teacher-forced exact-action accuracy was deliberately not treated as the main
success criterion. Final named output registers and all final memory words were
authoritative, and functionally equivalent alternative programs were accepted.

## 2. Context and relationship to prior Reflex work

I inspected the original Reflex README, model card, model/training/evaluation code,
Experiments 1–3 reports, and Experiment 4's source/report/results. Experiment 4's
source was restored from its local branch and imported directly; its VM and action
semantics were not modified. The original Reflex implementation was not changed.

Relevant prior findings reproduced or extended here are:

1. Original Reflex's 34/41 result does not imply that a small independently trained
   controller can acquire algorithms from traces.
2. Structured fields avoid the fixed-codebook inability to emit unseen words, but
   correct operation/register/immediate binding remains difficult.
3. Weight-programmed controllers are existence proofs, not evidence of extensible
   gradient learning.
4. Experiment 4's 72.44% action accuracy and 5.03% execution success illustrate the
   teacher-forcing/closed-loop gap and motivate my evaluation priority.
5. Execution-guided search was narrow and expensive in Experiment 4, so optional
   search was deferred until the representation comparisons were complete.

The supplied arXiv URL `2609.12303` is *Breaking the Token Ceiling: Distilling
Smaller, Stronger Byte Models* by Marathe et al., not a weight-space-programming
paper. It was inspected and is not used as architecture evidence. The supplied
weight-space blog and toy-example report were also inspected. Their methodological
relevance is independent execution verification, leakage auditing, and the
distinction between hand-compiled mechanisms and learned controllers.

## 3. Machine interface and closed-loop execution

The NCM has 16 uint32 virtual registers, 64 aligned uint32 memory words at
`0x5000`, an action PC, previous-operation/fault feedback, and a 256-action safety
bound. Actions are CONST, ADD, SUB, AND, OR, XOR, SHL, SHR, EQ, LT, LOAD, STORE,
BRANCH-if-nonzero, and HALT. Arithmetic wraps; LT is signed; SHR is logical;
memory accesses are checked and aligned.

Every A–E rollout follows:

```text
cached task representation + initial state
  → live state encoding → structured operation/operand prediction
  → deterministic VM action → updated live state
  → next prediction … → HALT/fault/budget
```

There is no source, assembly, JSON, tool call, or textual program in this loop.
Task representations are computed once and cached; warm rollouts make zero
backbone passes. The controller sees actual current registers, all sandboxed
memory, PC, feedback, structured stage ABI, and its recurrent state. It does not
see the reference program, reference PC map, next action, phase label, or
intermediate verifier score.

The evaluator records first reference-trajectory divergence, first actual VM
fault, subsequent propagation, return to a reference state, HALT behavior, and
alternative successful paths. Reference divergence is a diagnostic, not a claim
that every different intermediate state is semantically incorrect. End-to-end
correctness alone determines success.

## 4. Verified teacher data and leakage controls

### 4.1 Tasks and splits

The twelve primitive families are add3, bitmix, const/shift, conditional signed
arithmetic, range summation, repeated addition, popcount, shift-and-add
multiplication, array sum, memory copy, conditional counting, and search. Six
pair compositions appear in training. Nine different pair/triple compositions
are completely held out.

| Split | Scenarios | Verified reference steps | Maximum horizon |
|---|---:|---:|---:|
| Train | 1,024 | 28,724 | 95 |
| Validation | 128 | 3,563 | 94 |
| Test | 192 | 5,303 | 94 |
| OOD | 384 | 11,179 | 167 |

OOD contains 64 independently generated scenarios in each group:

- odd argument/output-slot parity (all other scenarios use even parity);
- unfamiliar/full-width operands, including signed and overflow edge cases;
- longer loops and arrays;
- unseen memory offsets/layouts;
- nine completely held-out pair/triple compositions;
- unseen natural-language paraphrases.

The same train families, evaluation inputs, verifier, and action budget apply to
A–F. Prompts contain stage descriptions, ABI slots, and parameters, never a
reference action sequence. Values are read from machine state. Exact initial-state
and action-trace collisions with training are asserted against. Held-out
composition assertions are checked structurally. Paraphrase templates are not
used for training representations.

### 4.2 Teacher verification and stored metadata

Teacher programs come from Experiment 4's general-purpose deterministic algorithm
templates, not from unverified model output. Each scenario is executed and checked
against separate Python task semantics, including every named output and all 64
memory words. Multiple randomized examples per family include zero/absent search,
signed comparisons, overflow, unfamiliar values, longer lengths, and memory
variants. Verification is not based on one input per algorithm.

`results/data/teacher_trajectories.json.gz` stores natural-language tasks,
canonical/paraphrase views, initial state, every verified action, every
intermediate state, final outcome, provenance, and verification metadata. Its
SHA-256 and per-split source hashes are in the dataset manifest. No Qwen-generated
text program was admitted as teacher data.

## 5. Models and distillation objectives

All controllers reuse Experiment 4's value-sensitive state/register attention,
96-wide state trunk, 128-wide GRU, operation head, three register-attention heads,
and immediate decoders. The primary inference models are 0.23–0.44M parameters,
well below the suggested 1–5M budget.

| Model | Conditioning | Inference parameters |
|---|---|---:|
| A scratch | Structured component/ABI encoder, no Qwen | 230,658 |
| B static | Masked mean-pooled Qwen hidden states | 335,394 |
| C token | Per-step cross-attention to Qwen token states | 354,210 |
| D latent | Eight persistent task/initial-state-derived plan vectors | 438,882 |
| E latent distill | D plus privileged program-plan training loss | 438,882 |
| F text | Frozen Qwen generates NCM assembly | 0 trainable; 0.5B frozen backbone |

The extra parameters in B–E are reported rather than hidden. Random-static,
shuffled-static, and shuffled-token controls preserve the relevant added pathway
while destroying pretrained task information. The structured component/ABI
encoder remains in A–E, so A is a strong scratch baseline and Qwen is not the only
source of algorithm labels.

For D/E, eight learned queries cross-attend to projected task token states and an
initial-state summary. The resulting vectors persist throughout execution and are
read by per-step cross-attention. They do not access a reference program.

E adds a training-only GRU/attention `ProgramPlanEncoder` over verified static
reference actions. Its student and teacher pooled plans use paired bidirectional
InfoNCE, cosine matching, and a variance penalty. The total loss is action loss +
0.1 × plan loss. In-batch negatives and variance regularization discourage constant
plans. The complete E model has 568,866 training parameters; removing the program
encoder and distillation projection leaves the same 438,882-parameter inference
architecture as D. A unit test explicitly removes these privileged modules and
runs task-only inference.

## 6. Training and fair-comparison protocol

The frozen backbone used final-layer hidden states from revision
`ea3f2471cf1b1f0db85067f1ef93848e38e88c25`. Mean pooling respects token masks;
variable-length float16 activations are cached and converted to float32 in the
controller. No prompt was truncated. Backbone gradients and fine-tuning were not
used.

Every direct run used seeds 0/1/2, AdamW at `1e-3` with cosine decay, weight decay
`1e-4`, batch 16, gradient clipping 1.0, 35 epochs, and identical scenario order.
The curriculum limited epochs 0–4 to at most 24 reference steps, epochs 5–9 to 48,
then introduced all trajectories. Each full run performed 2,025 updates and
838,680 verified step presentations. A 256-scenario A/B/D sample-efficiency grid
used the same schedule.

Teacher-forced training states come from verified execution trajectories.
Evaluation instead executes whatever legal action the model emits. All models use
the same structured masks and a 256-action limit. Random seeds, inputs, cached
representations, correctness checks, and evaluation budgets are fixed. Pretraining
exposure, added controller parameters, shared activation-extraction cost, E's
privileged training data, and F's different training regime are explicitly treated
as comparison differences.

Three-seed mean/sample-standard-deviation tables describe optimization variation.
For each B–E versus A comparison, a 5,000-replicate paired scenario-cluster
bootstrap resamples task IDs while retaining all paired seeds. With only three
seeds these intervals are exploratory, not definitive significance tests.

## 7. Primary quantitative results

### 7.1 Action prediction and closed-loop execution

Values are means ± sample standard deviations over three seeds.

| Condition | Test exact action | Test operation | Test success | OOD exact action | OOD success | Held-out compositions |
|---|---:|---:|---:|---:|---:|---:|
| **A scratch** | 69.99% ± 1.67 | 96.59% | **3.82% ± 1.67** | **60.49% ± 1.11** | **3.39% ± 0.69** | 0% |
| B static | 69.07% ± 1.12 | 96.47% | 3.47% ± 0.60 | 59.65% ± 0.92 | 2.95% ± 1.31 | 0% |
| C token | **70.72% ± 1.26** | **97.84%** | 3.65% ± 0.90 | 60.48% ± 1.82 | 2.78% ± 1.43 | 0% |
| D latent | 69.58% ± 1.74 | 97.16% | 3.30% ± 0.30 | 59.71% ± 1.26 | 2.60% ± 0.69 | 0% |
| E plan distill | 69.68% ± 0.91 | 96.57% | 2.95% ± 1.20 | 57.53% ± 1.07 | 1.65% ± 0.84 | 0% |

Paired success-probability differences versus scratch were:

| Comparison | Test difference [95% cluster interval] | OOD difference [95% cluster interval] |
|---|---:|---:|
| B − A | −0.35 pp [−2.26, +1.74] | −0.43 pp [−1.56, +0.69] |
| C − A | −0.17 pp [−1.74, +1.39] | −0.61 pp [−1.74, +0.52] |
| D − A | −0.52 pp [−1.91, +0.87] | −0.78 pp [−1.82, +0.26] |
| E − A | −0.87 pp [−2.60, +0.87] | −1.74 pp [−3.04, −0.43] |

Thus small action-accuracy gains do not survive closed-loop execution. E's OOD
degradation is the only interval here entirely on one side of zero, and it favors
scratch. These measurements do not support a statistically credible pretrained
execution improvement.

### 7.2 OOD shifts

| Condition | Registers | Values | Longer | Memory | Composition | Paraphrase |
|---|---:|---:|---:|---:|---:|---:|
| A scratch | **5.73%** | 0% | 1.04% | **4.69%** | 0% | **8.85%** |
| B static | 4.69% | 0.52% | 0.52% | 3.65% | 0% | 8.33% |
| C token | 4.69% | 1.04% | 0% | 3.65% | 0% | 7.29% |
| D latent | 4.17% | 1.04% | **1.56%** | 3.65% | 0% | 5.21% |
| E plan distill | 2.60% | **1.56%** | 0.52% | 2.08% | 0% | 3.12% |

The slightly higher D long-horizon mean corresponds to three successes across 192
rollouts versus two for A. It is not reliable evidence of plan coherence. Qwen
conditioning also did not improve unseen paraphrases; scratch had the highest
mean. OOD success remained low for every shift and model.

### 7.3 Horizon and family behavior

Test execution success by reference-trajectory length illustrates the absence of
a long-horizon breakthrough:

| Condition | 1–8 steps | 9–24 | 25–48 | 49–96 |
|---|---:|---:|---:|---:|
| A scratch | **7.41%** | 3.03% | **1.83%** | **3.12%** |
| B static | 3.70% | **6.06%** | **1.83%** | **4.17%** |
| C token | 6.17% | 5.05% | 1.37% | 3.12% |
| D latent | **7.41%** | 3.03% | 0.91% | 2.08% |
| E plan distill | 3.70% | **6.06%** | 0.91% | 3.12% |

Empty longer-horizon bins are not assigned artificial zero values; full counts
are in `metrics.json`. Successful behavior was concentrated in a few families.
For example, scratch solved 33.33% of const/shift tests but 0% of add3, bitmix,
copy, shift/multiply, array sum, and all complete compositions. C improved exact
operation prediction without expanding reliable family coverage. Per-family
counts and learning curves are provided rather than interpreting a few successes
as general algorithm acquisition.

### 7.4 Invalid actions, termination, alternatives, and recovery

| Condition | Test invalid-action rate | Premature incorrect HALT | Successful alternative paths (sum over 3 seeds) | Mean first divergence |
|---|---:|---:|---:|---:|
| A scratch | 0.80% | 64.58% | 9 | 0.97 |
| B static | 0.88% | 65.45% | 13 | 0.96 |
| C token | **0.57%** | 76.39% | 9 | 0.82 |
| D latent | 0.65% | 67.88% | 4 | 0.99 |
| E plan distill | 0.75% | 63.54% | 8 | 0.76 |

Structured decoding kept execution faults below 1%, but many policies halted with
wrong state. Some successful programs differed from the reference and were
correctly accepted; successful instruction efficiency was near or above the
reference (reference steps / predicted steps), showing that exact trace matching
would undercount functional success. Recovery here means eventual success after
reference divergence, not recovery after a sandbox fault; fault rollouts stop at
the first fault.

A representative scratch `add3` failure begins with the correct ADD operation but
uses `v14,v10` instead of the required input slots and writes to the wrong
destination. It then performs further additions and HALTs with an incorrect
result. A held-out `add3+conditional` trace continues adding while the reference
must switch to CONST/LT/BRANCH, demonstrating stage-transition failure. Complete
traces are saved for each family. Across retained seed-0 first mismatches, the
operation was already correct in 56/57 scratch, 56/57 static, 57/57 token, 55/57
latent, and 57/57 distilled traces.

## 8. Text-to-code comparison

Model F generated custom NCM assembly greedily with the same frozen Qwen, a
384-new-token cap, and no reference solutions. A strict assembler resolved labels
and executed programs in the same VM. The fixed stratified cohort contains 36
test tasks and nine tasks from each OOD group (90 total).

| Measurement | F text-to-code |
|---|---:|
| Full-cohort success | **3/90 = 3.33%** |
| Compile rate | 8/90 = 8.89% |
| Test-cohort success | 1/36 = 2.78% |
| OOD-cohort success | 2/54 = 3.70% |
| Held-out compositions | 0/9 |
| Mean generated tokens / backbone passes | 328.14 |
| Mean generation latency | 28.03 s |
| Total measured generation time | 2,522.42 s |
| Peak process RSS | 2,872 MiB |

All three successes were add3; text-to-code did not solve a loop, array algorithm,
or composition. Of 82 compile failures, 51 lacked a final HALT; other outputs used
invalid registers, x86-like MOV/memory syntax, or copied ISA documentation. Three
compiled programs faulted in the VM. Raw text and errors are retained.

| Direct condition | Success on the same 90 tasks | Mean warm closed-loop latency |
|---|---:|---:|
| A scratch | 3.70% ± 1.28 | 9.90 ms |
| B static | 3.33% ± 2.94 | 10.27 ms |
| C token | 2.96% ± 0.64 | 11.98 ms |
| D latent | 1.85% ± 1.28 | 13.38 ms |
| E plan distill | 3.70% ± 1.70 | 13.88 ms |

Cached direct inference is roughly 2,000–2,800× faster in mean task latency and
uses zero execution-loop backbone passes versus about 328 for generation.
Batch-amortized task-representation extraction cost 34.74 ms/task, so including
that preprocessing cost does not change the order-of-magnitude result. However,
A–E were supervised on action traces while F was zero-shot on a novel custom
assembly syntax. The result supports an efficiency advantage for this specific
comparison, not a universal native-versus-text correctness claim.

## 9. Representation controls and sample efficiency

The essential controls produced the following three-seed results:

| Condition | Test action | Test success | OOD action | OOD success | Composition |
|---|---:|---:|---:|---:|---:|
| B real static Qwen | 69.07% ± 1.12 | 3.47% ± 0.60 | 59.65% ± 0.92 | 2.95% ± 1.31 | 0% |
| Fixed random static | 65.26% ± 2.44 | 2.60% ± 0.90 | 57.29% ± 1.09 | 2.60% ± 0.45 | 0% |
| Shuffled static Qwen | 70.14% ± 1.60 | 3.99% ± 1.20 | **60.60% ± 1.15** | 3.30% ± 0.66 | 0% |
| C real token Qwen | 70.72% ± 1.26 | 3.65% ± 0.90 | **60.48% ± 1.82** | 2.78% ± 1.43 | 0% |
| Shuffled token Qwen | **70.92% ± 1.33** | **5.38% ± 1.83** | 60.28% ± 1.79 | **3.65% ± 0.78** | 0% |

Real static minus shuffled static was −0.52 pp on test (95% cluster interval
[−2.26, +1.22]) and −0.35 pp on OOD ([−1.30, +0.69]). Real token minus shuffled
token was −1.74 pp on test ([−3.82, +0.17]) and −0.87 pp on OOD
([−2.00, +0.26]). Thus the correctly assigned pretrained representations did not
outperform the same representation distribution with task correspondence
destroyed; the token control actually had a higher mean. Fixed random vectors
were worse than real static vectors, but that difference also included zero in
its intervals and does not establish an advantage over scratch. The shuffled
controls are the stronger evidence against useful cross-representation transfer.

The 256-scenario sample-efficiency comparison was:

| Condition | Test action (seed range) | Test success | OOD success |
|---|---:|---:|---:|
| A scratch | 44.01–46.52% | 0.17% ± 0.30 | 0.43% ± 0.15 |
| B static | 35.36–41.17% | 0% | 0.43% ± 0.15 |
| D latent | 42.75–44.39% | **0.52% ± 0.52** | **0.52% ± 0.26** |

D's low-data test mean corresponds to three successes over 576 rollouts versus
one for scratch. This is too sparse to claim improved sample efficiency. All
low-data models remained near zero and scored 0% on held-out compositions. Full
per-seed values and runtimes are in `metrics.json`. No representation claim
relies on a privileged program-conditioned evaluation.

## 10. Latent-plan analysis

D and E seed-0 diagnostics used frozen-plan linear probes and, separately, causal
execution ablations on the same first 64 test tasks. Feature reversal changes each
vector's dimensions; reversing vector order would be a no-op under attention.

| Diagnostic | D latent | E plan distill |
|---|---:|---:|
| 18-family test probe accuracy | 44.79% | **100%** |
| Const/shift parameter probe (11 tests) | 36.36% | 36.36% |
| Mean test off-diagonal cosine | **0.999956** | 0.077985 |
| Mean dimension standard deviation | 0.0099 | 1.0559 |
| Effective rank | 15.68 | 9.60 |
| Normal success on 64 tasks | 1/64 | 2/64 |
| Zero-plan success | 1/64 | 1/64 |
| Feature-reversed-plan success | 0/64 | 1/64 |

D exhibits near-complete directional collapse. A probe can still recover family
from tiny residual variation, illustrating why probe accuracy and effective rank
alone are insufficient. Zeroing D's plan leaves its one success unchanged;
feature reversal removes it. This suggests reliance on a near-constant direction,
not evidence of rich task-specific planning.

E avoids directional collapse and its family probe reaches 100%, but its parameter
probe remains at the same small-sample value. Zeroing or reversing E's plan removes
one of two successes, so the plan has a measurable behavioral effect. That effect
does not translate into an overall advantage over D or scratch. During E seed-0
training, paired student/teacher cosine similarity exceeded 0.99 while mean
all-pair similarity remained below 0.07 and projected student standard deviation
stayed near 0.98. The objective therefore optimized its representation target,
but matching these program-plan features did not transfer useful executable
behavior. Full metrics and family breakdowns are in the two diagnostics JSON files.

## 11. Compute, devices, and RV32I lowering

All controller training jobs ran sequentially on CPU. Text generation overlapped
some early controller jobs on MPS, so wall timings may include minor shared-host
contention. Peak memory is measured process RSS (`resource.getrusage`).

| Condition | Mean training time | Mean neural step | Mean max train/eval RSS |
|---|---:|---:|---:|
| A scratch | 216.7 s | 264 μs | 491 MiB |
| B static | 236.0 s | 272 μs | 872 MiB |
| C token | 371.3 s | 343 μs | 1,176 MiB |
| D latent | 221.9 s | 313 μs | 992 MiB |
| E plan distill | 267.9 s | 323 μs | 973 MiB |

Frozen activation extraction for all 1,728 prompts took 60.05 s on MPS (2,200 MiB
peak RSS). A separate eight-prompt benchmark measured 28.59 ms/prompt on MPS
versus 89.09 ms/prompt on CPU, with 2,808 MiB peak RSS. The two-epoch,
72-scenario controller benchmark showed the opposite device preference:

| Controller | CPU train / step | MPS train / step | CPU advantage |
|---|---:|---:|---:|
| Scratch | 3.67 s / 255 μs | 62.95 s / 3,708 μs | 17.1× train; 14.6× step |
| Token | 9.05 s / 328 μs | 109.00 s / 4,241 μs | 12.1× train; 12.9× step |

Scratch benchmark RSS was 330 MiB on CPU and 993 MiB on MPS; maximum token
benchmark RSS was 1,480 MiB. These measurements justify CPU controllers and MPS
bulk backbone extraction. Full data are in `device_benchmark.json`.

The reused RV32I lowering suite matched **128/128 randomized programs and 64/64
generated programs**, including 304 EQ actions and randomized virtual-to-physical
register bijections. Signed comparisons, overflow, logical shifts, memory,
branches, and HALT all matched. The exact differential result is in
`results/rv32_differential.json`.

## 12. Negative findings, limitations, and deviations

1. **No execution gain from pretrained representations.** B–D did not beat A;
   E degraded OOD execution. This is the central negative result.
2. **No composition.** Every direct condition scored zero on held-out complete
   algorithms. Text-to-code also scored zero on its smaller composition cohort.
3. **The structured ABI is a confound for broad foundation-model claims.** A–E
   retain algorithm component tokens. Qwen may add little because A already gets
   algorithm labels. This benchmark tests execution transfer, not whether Qwen
   can identify an algorithm from unconstrained language.
4. **The task distribution is small and templated.** It is not open-ended general
   programming. Paraphrases vary wording but retain explicit stage names/order.
5. **The text baseline is not training-matched.** F is zero-shot on a custom ISA;
   A–E are supervised. Text results should not be generalized to fine-tuned code
   models or familiar RV32I/Python generation.
6. **Baseline prompt development limitation.** Initial malformed text generations
   were used to debug generic assembly-syntax instructions before the final fixed
   prompt run. No reference solution or answer-specific correction was supplied,
   but this is not a pristine untouched-test prompt-development protocol.
7. **Only three seeds and low success counts.** Bootstrap intervals cannot rescue
   the small sample. Family rates are descriptive, not evidence of mechanisms.
8. **Teacher forcing remains dominant.** Auxiliary next-state prediction, DAgger,
   execution-outcome optimization, and execution-guided search were not added to
   this phase. The optional search phase was skipped to complete all primary
   controls and avoid repeating Experiment 4's expensive narrow result.
9. **One latent size.** Eight plans were measured; 4/16-plan sweeps, recurrent
   ablations, and backbone fine-tuning were not run. The backbone stayed frozen.
10. **Verifier scope.** Named output registers and all memory words are checked;
    scratch registers may be clobbered. Generic prompt wording about preserving
    registers should be read subject to that explicit verifier scope.
11. **Diagnostics are limited.** Linear probes do not establish algorithmic
    mechanism. RSS measures process memory, not a complete unified-memory
    allocation profile.

## 13. Conclusions and final research questions

### 1. Do pretrained code-model hidden states improve native computational action prediction?

They slightly improved token-conditioned exact action/operation accuracy, but not
the metric that matters: end-to-end execution. Static, token, and latent models
were all below scratch mean test/OOD success. The paired results do not support H1.

### 2. Is a static task embedding sufficient, or are richer token-level representations necessary?

Neither was sufficient for reliable control. Token conditioning produced the best
operation accuracy, suggesting richer access can help local operation selection,
but its test success was 3.65% versus 3.82% scratch and its premature-HALT rate was
the highest. Richer tokens are not a solution to state grounding or long-horizon
execution.

### 3. Do learned latent plans improve execution coherence?

Not in the measured architecture. D had lower overall success and no composition
success. Its one additional long-horizon success across three runs is not credible
evidence. D's plans were nearly constant and zeroing them did not change its small
diagnostic-cohort success. E produced non-collapsed, family-probeable plans with a
measurable ablation effect, but still degraded execution. No performance claim
rests on probe accuracy.

### 4. Does teacher-program distillation transfer useful algorithmic knowledge?

The tested contrastive plan matching transferred measurable representation
similarity, not executable competence. E reduced test success to 2.95% and OOD to
1.65%. H3 is not supported. A different target or execution-level distillation
objective would be needed.

### 5. Can the model compose algorithms not supplied as complete training programs?

No. Every A–E model and seed scored 0% on the held-out composition group. This is
a decisive negative result and reproduces Experiment 4's core limitation.

### 6. How does direct-action execution compare with text-to-code?

Direct execution is dramatically cheaper at inference and accepts alternative
action sequences without compilation. Correctness is comparably low on the shared
cohort, with scratch/E at 3.70% and text at 3.33%. The supervised-versus-zero-shot
training mismatch prevents a broad architectural correctness conclusion.

### 7. What is the primary remaining bottleneck?

**Grounded operand/stage control under closed-loop execution**, not operation
vocabulary or pretrained task identification. Operation accuracy exceeds 96%, yet
first divergence occurs around action one, retained first errors are overwhelmingly
register/immediate errors, and incorrect HALT is common. Long-horizon credit
assignment and recovery compound this binding problem.

### 8. What architecture is recommended for Reflex V2?

Keep deterministic structured actions, execution masks, value-sensitive register
attention, and semantic verification. Do not make a larger static Qwen embedding
or latent plan the main bet. Use a hierarchical controller with explicit subgoal/
stage state, execution-grounded operand binding, closed-loop dataset aggregation,
and execution-level credit assignment. Pretrained task representations should be
an optional input whose contribution is tested after removing structured algorithm
labels. A privileged teacher should supply executable subgoal trajectories and
counterfactual state corrections, not just a latent vector to match.

### 9. Is there evidence that native neural computation can outperform text-mediated computation?

There is evidence of much lower inference latency and fewer backbone passes in
this controlled implementation. There is no evidence of superior algorithmic
correctness, composition, or generalization. The central Reflex vision remains
unvalidated as an accuracy advantage.

### 10. What is the smallest decisive next experiment?

Use one loop primitive and one held-out two-stage composition, remove component
identity tokens from every controller, and compare Qwen-token, random-token, and
shuffled-token conditioning under identical closed-loop DAgger with executable
stage/subgoal supervision. Pre-register a task-only execution-success threshold on
fresh compositions and report warm/cold cost. This small experiment simultaneously
tests whether pretrained representations matter when labels are absent and whether
closed-loop credit assignment addresses the measured first-action binding errors.
If it cannot outperform shuffled representations, pretrained cross-representation
conditioning should be deprioritized.

## 14. Reproduction and artifact map

Run `bash experiments/cross_representation_distillation/reproduce.sh` from the
repository root. `README.md` gives individual commands. `results/metrics.json`
contains configurations, seeds, source/dataset hashes, git/environment data,
per-run split metrics, aggregate statistics, paired comparisons, text-cohort
costs, and learning histories. Raw per-scenario outcomes and representative
failure traces are separate JSON files. Plots cover learning, execution success,
OOD/composition, accuracy versus horizon, and latent diagnostics. Local
checkpoints and the roughly 415 MB representation cache are saved but intentionally
not committed.
