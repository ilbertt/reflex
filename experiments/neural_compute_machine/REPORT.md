# Experiment 4: Neural Compute Machine

## Executive summary

I implemented the VM, three controllers, verified algorithmic data generator,
closed-loop evaluator, execution-guided search, distillation path, and RV32I
backend, and ran 27 main training/evaluation jobs (three data sizes × three
models × three seeds).

The strongest controller, **NCM with register attention**, achieved **72.44% ±
0.22 test action accuracy but only 5.03% ± 0.30 end-to-end test success** and
3.96% ± 0.36 OOD success. Structured RV32I achieved 61.42% action accuracy and
2.95% test success; categorical NCM achieved 60.83% and 1.74%. **Categorical NCM
does not beat RV32I**, so the measurements do not support an ISA-only advantage.
They instead associate the improvement with value-sensitive register attention.

No controller solved any held-out algorithm composition. Some loop, conditional,
and memory primitives were learned, but longer-horizon OOD success was only
1.04% for the best model. Execution-guided search improved one 32-task register-
shift cohort from 9.38% to 18.75%, at 406.5 versus 21.4 forward passes/task, but
remained at 0% on 32 held-out compositions. Distilling three recovered traces
reduced, rather than improved, subsequent model-only success.

The RV32I backend matched exact VM final state and execution counts for **128/
128 randomized and 64/64 generated programs**, including 304 EQ actions and
randomized physical register allocations. The deterministic reference solved
640/640 evaluation tasks. Thus this phase is a mixed/negative algorithm-learning
result with a successful exact-lowering component, not a demonstration of
practical neural algorithm control.

## 1. Research context and hypothesis

The experiment tests a specific claim: choosing operations and abstract values in
a small neural-native VM may be easier to learn than predicting structured RV32I
instructions. It does not ask neural weights to perform the arithmetic. The VM
or Unicorn executes every primitive exactly.

I reviewed original Reflex's README, model, grounded training loop, and
execution-based evaluator, plus Experiments 1–3. Those experiments establish
that structured decoding can represent unseen RV32I words, but also show that
hand-programmed recurrent controllers are difficult to extend with gradients.
Accordingly, all controllers here are randomly initialized and gradient trained;
no programmed FSM or weight-space circuit is used.

The supplied <https://arxiv.org/pdf/2609.12303> is *Breaking the Token Ceiling:
Distilling Smaller, Stronger Byte Models* by Marathe et al., not a weight-space
programming paper. It is not evidence for this experiment. The supplied
weight-space-programming blog and toy-example report were inspected. Their
relevant methodological lesson here is to distinguish programmed existence
proofs from learned controllers and to audit evaluation leakage.

## 2. Machine and action interface

The deterministic VM has:

- 16 mutable uint32 virtual value slots;
- 64 aligned uint32 words at absolute addresses `0x5000..0x50fc`;
- an execution position, last-operation/fault feedback, explicit HALT, and a
  256-action safety bound;
- CONST, ADD, SUB, AND, OR, XOR, SHL, SHR, EQ, LT, LOAD, STORE, and
  conditional BRANCH-if-nonzero.

ADD/SUB wrap modulo \(2^{32}\), LT compares signed int32 values, SHR is logical,
and shift counts use the low five bits. Loads/stores reject unaligned or
out-of-sandbox addresses. BRANCH uses a signed relative action offset. State
cloning is deterministic. There are no SORT, POPCOUNT, MULTIPLY, or other
algorithm-specific instructions.

A controller emits `(operation, destination, source1, source2, immediate)`
directly as tensors. Losses and decoding mask fields irrelevant to the selected
operation. The controller sees task component tokens and argument/output ABI
slots, live registers and memory, actual current execution position, and its own
last-operation/fault feedback. It never receives a reference action, reference
PC map, program phase, or intermediate oracle score.

### Controllers

All use the same bit/numeric state encoder, task encoder, state cross-attention,
GRU, and 50-epoch full-trajectory teacher-forced optimization budget.

| Condition | Register selection | Action space | Parameters |
|---|---|---|---:|
| NCM attention | query/key over current register tokens | 14 NCM ops, 16 slots | 230,658 |
| NCM categorical | three fixed linear classifiers | 14 NCM ops, 16 slots | 190,386 |
| Structured RV32I | three physical-register classifiers | 13 RV32I ops, 32 registers | 197,985 |

NCM-categorical vs RV32I is the cleaner ISA comparison. NCM-attention vs
NCM-categorical isolates register attention. Attention has about 21% more
parameters than categorical NCM; the models are comparable, not exactly
parameter matched.

## 3. Verified data and leakage controls

The generator covers add3, bitwise mixing, constant/shift construction,
conditional arithmetic, sum/counter loops, repeated addition, popcount,
shift-and-add multiplication, array sum, memory copy, conditional counting, and
search. Six pair compositions occur in training. Nine different pair/triple
compositions are entirely held out.

Every reference program is executed in the VM and checked against separate
Python semantics, including all final memory words and named output slots.
Exact execution-trace signatures include initial state and actions and are
checked for train/evaluation collisions. Scenario seeds and IDs are disjoint.
The register OOD split uses odd argument/output-slot parity; every training,
validation, test, and other OOD scenario uses even parity. This is a strict
distribution-level separation, not merely a claim that random seeds differ.

| Split | Scenarios | Verified reference steps | Maximum horizon |
|---|---:|---:|---:|
| Train | 1,024 | 28,724 | 95 |
| Validation | 128 | 3,563 | 94 |
| Test | 192 | 5,303 | 94 |
| OOD | 320 | 9,935 | 167 |

OOD contains 64 scenarios for each of: register-slot parity, unfamiliar/full-
width operands, longer loops and arrays, unseen memory offsets, and held-out
algorithm compositions. Data hashes are in `results/data/manifest.json`.

## 4. Evaluation and search protocol

Teacher-forced action accuracy is measured on reference states. Closed-loop
rollouts instead execute whatever legal action the model predicts. Success
requires HALT and the independently specified final output/memory state. A
non-reference program can therefore pass. Invalid-action rate counts execution
faults per neural decision; structured decoding itself always supplies the
required fields.

The deterministic baseline executes the verified reference programs. RV32I
uses dynamic emit/write/step in Unicorn with no code-memory observation, as in
original Reflex. Main traces exclude EQ so every used NCM action lowers to one
RV32I instruction. EQ is tested separately in the backend.

Execution-guided search is an NCM beam of width four with at most 512 forward
passes and 128 actions per task. Each node expands at most two operation choices
and greedy/single-field alternatives. Exact execution faults and exact repeated
states are pruned. The task-specific final-state verifier runs **only at HALT**;
there is no intermediate progress oracle or reference-action lookup. Search and
model-only results are measured on the same tasks. Additional successful
trajectories are distilled with five low-LR epochs and 256 replay scenarios.

### 4.1 Full-data execution and action prediction

Values are three-seed means ± sample standard deviations. Execution success is
the primary metric. Full training uses 1,024 scenarios and 1,436,200 verified
step presentations per run.

| Controller | Test action | Test success | OOD action | OOD success | Held-out compositions |
|---|---:|---:|---:|---:|---:|
| **NCM attention** | **72.44% ± 0.22** | **5.03% ± 0.30** | **57.88% ± 2.16** | **3.96% ± 0.36** | 0% |
| NCM categorical | 60.83% ± 0.63 | 1.74% ± 0.30 | 53.61% ± 1.03 | 0.62% ± 0.31 | 0% |
| Structured RV32I | 61.42% ± 1.62 | 2.95% ± 0.60 | 54.86% ± 1.30 | 0.94% ± 0.31 | 0% |
| Deterministic reference | N/A | **100%** | N/A | **100%** | **100%** |

At epoch 5, validation action accuracy is already 48.79% ± 1.27 for NCM
attention, 34.64% ± 0.70 for categorical NCM, and 28.69% ± 1.46 for RV32I. At
epoch 25 the values are 70.73%, 58.14%, and 58.36%. This supports an optimization
advantage for the attention model. It does not establish an ISA-only advantage:
categorical NCM and RV32I are close in action accuracy, and RV32I has higher
mean closed-loop success.

### 4.2 OOD shifts and algorithm families

| Controller | Registers | Unfamiliar values | Longer horizons | Memory layouts | Held-out compositions |
|---|---:|---:|---:|---:|---:|
| NCM attention | **10.94% ± 1.56** | 0.52% ± 0.90 | 1.04% ± 1.80 | **7.29% ± 3.61** | 0% |
| NCM categorical | 1.56% ± 0.00 | 0% | 0% | 1.56% ± 1.56 | 0% |
| Structured RV32I | 2.08% ± 0.90 | 0.52% ± 0.90 | 0.52% ± 0.90 | 1.56% ± 1.56 | 0% |

For NCM attention, mean test success by nonzero primitive family is popcount
21.21%, const/shift 18.18%, sum-range 15.15%, bitmix 9.09%, conditional counting
9.09%, find 6.06%, conditional arithmetic 3.03%, array sum 3.03%, and copy 3.03%.
Add3, repeated addition, shift-and-add multiplication, and every complete
composition are at 0%. Each primitive has only 11 test scenarios per seed, so
these family rates are descriptive and coarse.

This is evidence that execution traces can produce limited loop, branch, load,
and store behavior. It is not reliable algorithm acquisition. In particular,
near-zero long-horizon and zero composition results bound RQ3/RQ4 claims.

### 4.3 Sample efficiency

| Training scenarios | NCM attention test action / OOD success | NCM categorical test action / OOD success | RV32I test action / OOD success |
|---:|---:|---:|---:|
| 64 | 12.92% / 0% | 8.30% / 0% | 6.90% / 0% |
| 256 | 52.01% / 0.94% | 37.02% / 0.42% | 34.00% / 0.42% |
| 1,024 | **72.44% / 3.96%** | 60.83% / 0.62% | 61.42% / 0.94% |

NCM attention is consistently more sample efficient in action prediction and
has the best full-data execution. Absolute OOD execution remains below 4% at
every measured size. No low-data condition approaches reliable control.

### 4.4 Execution-guided search and distillation

| 32-task cohort | Model only | Model + search | Mean model forwards | Mean search forwards |
|---|---:|---:|---:|---:|
| OOD register shifts | 9.38% | **18.75%** | 21.4 | 406.5 |
| OOD held-out compositions | 0% | 0% | 13.4 | 490.0 |

Search recovers three additional register-shift tasks and no compositions. It
performs about 2,517 and 3,076 exact candidate executions/task in the respective
cohorts. This is a narrow positive RQ5 result with a substantial inference cost,
not a solution to composition.

Three recovered trajectories were distilled for five epochs with 256 replay
scenarios (85 updates, 35,900 step presentations, 7.18 s). Same-cohort model-only
success falls from 9.38% to 3.13%. On the clean test split, the base seed-0 model
falls from 4.69% to 3.13%; validation stays at 2.34%, and full OOD changes from
4.38% to 4.06%. **The tested distillation does not improve model-only execution.**

### 4.5 Research-question verdicts

| RQ | Verdict from these measurements |
|---|---|
| **RQ1: neural-native ISA improves learning efficiency?** | **Only in combination with register attention.** NCM attention leads action accuracy, early learning, and execution. Categorical NCM does not outperform RV32I, falsifying an ISA-only interpretation. |
| **RQ2: removing physical allocation improves composition?** | **Not supported.** All models score 0% on held-out compositions; categorical NCM is not better than RV32I. Exact backend allocation is not evidence of learned composition. |
| **RQ3: learn loops, memory and conditionals from traces?** | **Weakly, for some primitives.** Nonzero popcount/sum/find/copy/conditional results demonstrate partial acquisition, but success is low and longer-horizon generalization is at most 1.04%. |
| **RQ4: compose learned operations into unseen algorithms?** | **No.** Zero held-out pair/triple success for every model and seed, including the search cohort. |
| **RQ5: execution-guided search improves generalization?** | **Narrowly yes for register shifts, no for compositions.** Search adds 3/32 successes at about 19× the forwards; distillation degrades model-only execution. |
| **RQ6: lower actions to RV32I exactly?** | **Yes for the tested corpus.** All 192 differential programs match registers, memory, termination and execution counts. |

## 5. RV32I lowering

Lowering is action-local except for resolving relative branch offsets. CONST
uses ADDI with x0; ALU/memory actions use their direct RV32I equivalents; BRANCH
uses BNE against x0; HALT uses the Reflex JAL-x0 self-loop convention. EQ uses
XOR followed by SLTIU with one. A deterministic bijection allocates 16 virtual
slots to 16 nonzero physical registers; randomized allocations are tested.

The final suite passes **128/128 randomized programs and 64/64 generated
programs**, with no mismatches. It includes 304 executed EQ actions, signed and
unsigned edge cases, overflow, logical shifts, aligned memory, taken and backward
branches, HALT, and randomized virtual-to-physical bijections. Equality covers
all 16 virtual slots, all 64 memory words, HALT, and RV32I instruction count after
accounting for executed EQ expansions. Raw results are in
`results/rv32_differential.json`.

This demonstrates semantic lowering, not neural program synthesis: the backend
never selects an algorithm or fills in a high-level task.

## 6. Compute and reproducibility

All final training and closed-loop comparisons ran sequentially on CPU. The
following are measured means over three full-data seeds. Inference latency is a
200-step single-example neural-head benchmark, excluding VM/Unicorn time.

| Controller | Training time | Neural step | OOD invalid rate | Actions per OOD success | Forwards per completed OOD task | Max train/eval RSS |
|---|---:|---:|---:|---:|---:|---:|
| NCM attention | 326.2 ± 25.4 s | 258 µs | 0.50% | 24.25 | 17.99 | 519 MiB |
| NCM categorical | 221.8 ± 7.5 s | 209 µs | 1.66% | 7.50 | 13.90 | 500 MiB |
| Structured RV32I | 232.2 ± 1.3 s | 219 µs | 1.48% | 16.44 | 15.46 | 526 MiB |

Mean complete OOD rollout times, including execution, are approximately 7.50 ms
(attention), 5.13 ms (categorical), and 5.43 ms (RV32I). Failures often terminate
or fault early, so these are not successful-task latency estimates. The
deterministic VM reference averages 29.38 actions and 37.12 µs per complete task
over 640 evaluation scenarios.

An isolated two-epoch, 72-scenario benchmark measured:

| Device | Training time | Single neural step | Peak RSS |
|---|---:|---:|---:|
| CPU | **1.59 s** | **256 µs** | 407 MiB |
| MPS | 9.08 s | 3,713 µs | 1,021 MiB |

CPU is 5.7× faster for this small training workload in the measured
configuration. MPS allocator/dispatch overhead dominates; MPS was not used for
the main grid. Maximum measured process RSS across the reported controls and
training is about 1.0 GiB, safely below 12 GB. Environment: Apple M3 Pro, 18 GB
unified memory, arm64 macOS, Python 3.12.13, PyTorch 2.4.1, NumPy 2.5.4,
Unicorn 2.1.4. Base git commit: `9f0657299457e3d0985efee8c95eff6d125f6e53`.

Run `bash experiments/neural_compute_machine/reproduce.sh` to regenerate data,
tests, all 27 main runs, search/distillation, controls, and aggregate metrics.
`results/metrics.json` contains every seed, histories, raw split metrics,
environment, and dataset manifest; `results/summary.md` contains generated
tables.

## 7. Limitations

This is a small task-token benchmark, not natural-language-conditioned general
programming. The component token names identify algorithms such as popcount;
the neural model must still synthesize them from primitives. Current PC is valid
machine state but can support stage memorization on familiar templates. Explicit
virtual destinations remain: automatic destination allocation was not tested.
The main backend map is `v_i → x_(i+1)`, so arbitrary allocation is a backend
test, not an extra training difficulty for RV32I.

NCM branch offsets count actions while RV32I offsets count bytes; both use eight
bits in the controller, but their maximum reach differs. Used offsets are small.
EQ's extra expressive convenience is excluded from the main comparison.
Virtual slots also halve the register-classification width relative to RV32I;
that is part of the proposed abstraction, but a confound for any claim based only
on attention vs RV32I. NCM-categorical supplies the relevant control.

The final-verifier-guided search requires task-specific tests and is much more
expensive than greedy control. Distillation on recovered evaluation tasks is a
same-cohort improvement measurement, not clean evidence of generalization to
new tasks. No text-to-code baseline was run, so these results cannot support a
broader claim that neural-native actions outperform text-based computation.
The deterministic reference remains the practical upper bound for these known
algorithms.
