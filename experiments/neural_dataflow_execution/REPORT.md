# Experiment 6B: Neural Dataflow Execution and VLA-Inspired Action Decoding

## Executive summary

This experiment asked whether Reflex should manipulate persistent computational
values instead of repeatedly selecting register destinations and sources. The
work began with a causal operand diagnosis, then implemented an exact SSA
value machine, categorical and pointer-attention controllers, a bounded
multi-action decoder, and deterministic RV32I lowering.

The Phase 0 diagnosis supports the operand hypothesis. Across three Experiment
5 scratch seeds, closed-loop test success changes from **3.82%** at baseline to
**8.16%** with both sources, **8.33%** with destination only, and **49.83%**
with all operands. Operation-only correction gives 4.17%. Token-conditioned
controllers show the same pattern: all operands raise test success from 3.65%
to **64.93%**. Oracle actions are used only on exact verified reference states;
the evaluator does not apply reference next actions after divergence.

Across three seeds, pointer attention reaches **14.76% ± 3.84 test** and
**11.55% ± 3.28 OOD** execution success, compared with 3.82%/3.39% for scratch
register controllers. Categorical dataflow sources reach only **2.26%/1.82%**.
Paired pointer-minus-scratch differences are +10.94 percentage points on test
(95% scenario-cluster interval +7.12 to +15.10) and +8.16 on OOD (+5.56 to
+10.76). Thus deleting destination prediction alone is insufficient;
value-sensitive pointer attention is central. Full tables are in
`results/summary.md` and `results/metrics.json`.

This is not a composition breakthrough. All three pointer and categorical seeds
score **0%** on the original held-out compositions and on a new 64-task
filter/accumulate/store composition split. Pointer success is exactly unchanged
under both value-observation permutations and actual random VM-handle bijections.
The backend is exact on **193/193**
static programs, including all 128 original/critical held-out compositions, and
matches **34/34** successful neural-generated test traces after unrolling.

VLA-inspired multi-action decoding is negative in this bounded test. The same
chunk-trained model scores 18.23% with one-action feedback, 5.73% when committing
two actions, and 2.08% with open-loop four/eight-action commits. Commit-one
restores success only by increasing generation work and latency. All critical
chunk conditions score 0%.

The resulting recommendation is to retain exact dataflow execution and pointer
attention, but to shift the next learning experiment to closed-loop stage
composition and recovery. Automatic value allocation is a useful interface;
it is not an algorithm-learning mechanism.

## 1. Research hypotheses

| ID | Hypothesis | Decisive measurement |
|---|---|---|
| H0 | Operand binding causally limits previous controllers. | Ten field interventions on reference states and in actual closed-loop execution. |
| H1 | Automatic value allocation reduces destination errors and improves execution. | Register scratch versus categorical dataflow; destination head is structurally absent. |
| H2 | Pointer attention improves source-value binding over categorical handles. | Source accuracy, closed-loop execution, OOD, and permutation robustness. |
| H3 | Provenance/dependency features and persistent state aid long-horizon execution. | No-provenance and feedforward ablations under the same training schedule. |
| H4 | Exact compositional constants outperform legacy or autoregressive bits. | Constant accuracy and functional execution, not bits alone. |
| H5 | Dataflow primitives compose into algorithms never seen as complete programs. | Nine original held-out compositions plus filter/accumulate/store. |
| H6 | VLA-inspired chunks improve success, coherence, or efficiency over one-action decoding. | Chunk sizes 1/2/4/8, full validity, commit prefixes, replanning and latency. |
| H7 | Dataflow computations lower exactly to RV32I. | Randomized static differential tests and successful neural-trace tests. |

The main correctness criterion is functional execution. Named RETURN values and
all 64 task-memory words must match independent task semantics after HALT.
Alternative successful programs are accepted. Teacher-forced action agreement
is secondary and operation-specific irrelevant fields are excluded.

## 2. Repository and reference context

The branch `experiment/neural-dataflow-execution` was created from commit
`a7579b63909b506fccbf7a150d15b801ff63c953`, the completed Experiment 5
implementation. The local branch named `experiment/5` pointed to main and did
not contain that implementation, so the completed
`experiment/cross-representation-distillation` commit was used as the actual
base. Existing artifacts were preserved. Only
`experiments/neural_dataflow_execution/` was added.

I inspected the original Flamingo-style live-state Reflex controller, grounded
training/evaluation, RV32I/Unicorn wrapper, Experiment 1–3 programmed recurrent
controllers, Experiment 4 NCM/search/backend, and Experiment 5 conditioning,
execution, diagnostics, and traces. Previous saturated programmed circuits were
not reused. All controllers here are small randomly initialized gradient-trained
networks.

The inspected VLA references were:

- <https://github.com/huggingface/lerobot/blob/main/media/readme/VLA_architecture.jpg>
- <https://huggingface.co/docs/lerobot/main/en/lingbot_vla_v2>
- <https://huggingface.co/docs/lerobot/main/en/vla_jepa>

The relevant ideas are cached task context, live-state encoding, an action
expert, chunking, and receding-horizon execution. LingBot's continuous 55-D motor
vectors and VLA-JEPA's continuous flow matching/video world model are not valid
as unchanged CPU-action decoders. This experiment uses categorical structured
actions and placeholders. It does not download a VLA or LLM checkpoint.

## 3. Phase 0: controlled operand diagnosis

### 3.1 Two distinct evaluation modes

**Reference-state intervention** runs the recurrent model on verified reference
states, decodes a prediction, and replaces selected fields with the verified
reference action. This measures local field sensitivity without allowing state
divergence.

**Closed-loop intervention** starts from the task's initial state and executes
every resulting action. The complete actual machine state—registers, memory, PC,
and step—must equal the verified reference state before an oracle is available.
After any divergence, the model continues without reference actions. Oracle
availability and post-divergence steps are recorded. Consequently, a strong
intervention can remain on-reference longer, while a weak intervention exposes
the undefined divergent-state problem rather than hiding it.

Control injection corrects a wrong branch/non-branch decision; on a reference
BRANCH it also supplies condition and target. Immediate injection applies to
CONST. “All operands” includes destination, both sources, CONST immediate, and
branch condition/target, but not arbitrary operation choice. “All fields” also
injects operation and is the evaluator sanity check.

### 3.2 Full quantitative intervention results

Values are three-seed means ± sample standard deviations. TF is reference-state
exact-action accuracy; CL is actual closed-loop execution success.

| Intervention | Scratch test TF | Scratch test CL | Scratch OOD CL | Token test TF | Token test CL | Token OOD CL |
|---|---:|---:|---:|---:|---:|---:|
| Unmodified | 69.99% | 3.82% ± 1.67 | 3.39% ± 0.69 | 70.72% | 3.65% ± 0.90 | 2.78% ± 1.43 |
| Operation | 70.98% | 4.17% ± 1.88 | 4.17% ± 0.45 | 71.24% | 3.99% ± 1.31 | 3.12% ± 1.19 |
| First source | 76.00% | 5.21% ± 1.38 | 5.30% ± 1.05 | 76.44% | 5.38% ± 0.60 | 3.99% ± 1.53 |
| Second source | 75.13% | 4.34% ± 1.83 | 3.73% ± 0.84 | 76.27% | 4.17% ± 1.04 | 2.86% ± 1.38 |
| Both sources | 82.24% | 8.16% ± 0.80 | 7.03% ± 1.45 | 83.17% | 8.68% ± 0.60 | 5.47% ± 1.45 |
| Destination | 75.55% | 8.33% ± 3.65 | 7.81% ± 2.23 | 76.56% | 7.99% ± 1.83 | 8.68% ± 3.55 |
| Immediate | 70.30% | 6.94% ± 0.80 | 6.94% ± 0.99 | 71.02% | 6.77% ± 1.38 | 6.08% ± 1.73 |
| Control flow | 73.49% | 4.34% ± 1.67 | 4.17% ± 0.45 | 73.74% | 4.17% ± 1.38 | 3.12% ± 1.19 |
| All operands | 96.59% | **49.83% ± 10.16** | **48.00% ± 5.62** | 97.84% | **64.93% ± 24.15** | **60.07% ± 17.37** |
| All action fields | 100% | **100%** | **100%** | 100% | **100%** | **100%** |

The exact per-seed values, operation confusion matrices, field confusion,
horizon bins, and traces are in `results/oracle_interventions.json`; compact
means are in `results/oracle_summary.json` and `results/summary.md`.

### 3.3 Causal decomposition and divergent-state limitation

Across the three scratch first mismatches on test, 328 are wrong destinations,
205 wrong value identities, 25 wrong constants, four control-flow errors, and
one other wrong operation. On OOD the counts are 600 destination, 410 value
identity, 104 constant, 13 control flow, nine other operation, and two premature
termination. Token counts are similar. There is a single 12-bit encoding per
CONST value, so a distinct wrong-encoding/wrong-value distinction is zero by
construction at first mismatch; branch targets and constant values are counted
separately.

Baseline scratch/token predictions remain on a reference state for only 6.60%/
6.92% of test decisions. With all operands this rises to 60.25%/78.69%. The
remaining post-divergence decisions have no well-defined oracle and receive no
reference action. All-field intervention remains on-reference 100% and solves
100%, validating the intervention path.

**Decision gate:** source and destination binding are substantial causal
bottlenecks. Automatic destination allocation and source-value pointer attention
are justified. Operation-only and control-only gains are small, so the new ISA
does not add algorithm-specific operations or a larger operation vocabulary.
The residual gap from all operands to all fields also shows that binding is not
the whole problem; operation/stage coherence remains.

## 4. Dataflow ISA and runtime semantics

### 4.1 Actions and values

The neural model emits `DFAction(op, src1, src2, src3, immediate)` tensors. There
is no destination field. Human-readable strings are never generated or parsed.

| Class | Operations | Runtime behavior |
|---|---|---|
| Constants | CONST | Signed 12-bit exact constant converted to uint32. |
| Arithmetic | ADD, SUB | Modulo \(2^{32}\). |
| Bitwise | AND, OR, XOR, SHL, SHR | Exact 32-bit; logical right shift; five-bit count. |
| Comparison | EQ, LT | Boolean value; LT is signed int32. |
| Memory | LOAD, STORE | Little-endian aligned 32-bit access in a 256-byte sandbox. |
| Choice/merge | SELECT, PHI | Three-source choice; predecessor-specific loop merge. |
| Control/output | BRANCH, RETURN, HALT | Conditional relative PC, ordered task output, termination. |

Sixteen explicit initial inputs represent the original task state. Every CONST,
ALU, LOAD, SELECT, or PHI action allocates a fresh immutable runtime identity.
Values record content, creation operation, actual dependency handles, creation
step/index, input provenance, and use count. Sources must refer to existing
handles. A LOAD value does not alias later memory mutation. STORE is an ordered
side effect and creates no ordinary value.

The online VM has no reference program or verifier in its control loop. It
validates dependencies, immediates, branch bounds, memory addresses, HALT state,
and the 256-action bound before/while executing. Invalid actions are measured,
not silently corrected.

### 4.2 Loops: pruned SSA and PHI, not hidden unrolling

A verified NCM program is converted to static single-assignment form using basic
blocks, liveness, dominators, dominance frontiers, PHI placement, and renaming.
Original register writes become definition sites. Initial references `-r-1`
identify explicit inputs. Backward branches revisit static instructions but each
execution creates fresh runtime values.

For example, the compiled sum-range loop contains a header PHI for the counter
with entry/backedge incoming definitions and another PHI for the accumulator.
The exit PHI selects the final accumulator, then RETURN exposes it. There is no
SUM_RANGE or loop operator in the ISA. This supports the benchmark horizons
without bounded oracle unrolling.

### 4.3 Verification and leakage controls

All 1,728 inherited scenarios plus 64 critical scenarios compile and verify. The
inherited training set has 41,681 dynamic dataflow reference actions and 3,464
static PHI sites. Test has 192 scenarios/7,693 actions; original OOD has
384/16,173. Explicit PHI and RETURN actions make these sequences longer than the
28,724 register-training actions; this non-equivalence is disclosed.

Train/validation/test/OOD retain the original disjoint IDs, inputs, and exact
trace checks. Training has 12 primitive families and six complete compositions;
nine pair/triple compositions remain entirely held out. OOD separately covers
register ABI parity, full-width values, longer loops/arrays, unseen memory,
compositions, and paraphrases.

The added `critical` split contains 64 filter → signed accumulate → memory store
programs with multiple randomized inputs and layouts. It uses only LT, ADD,
LOAD, STORE, CONST, and BRANCH primitives already seen in other tasks. Its full
three-component template is absent from training. The final sum, count, length,
and every memory word are checked.

## 5. Value-pointer controller

All models use the Experiment 4 structured component/ABI task encoder, a 96-wide
state trunk, and a 128-wide GRU. Value contents use 32 bits plus unsigned/signed
numeric features. With provenance enabled, tokens additionally use creation op,
dependency op/content summaries, actual creation/use metadata, and input
provenance. No value token contains an arbitrary handle embedding or observation
position embedding. Memory positions, but not value positions, have embeddings.

State cross-attention covers values, all 64 memory words, and actual PC. The
operation head chooses the primitive. Pointer heads dot a query against current
value keys. Source two can condition on the selected first value; source three
can condition on the second. During supervised training selected sources are
teacher-forced; inference uses predictions. Pointer logits are masked to live
values.

The categorical control has three fixed classifiers over 288 possible handles,
masked to live handles, and no pointer-content keys. Both representations remove
destination prediction. Pointer and categorical models have 285,641 and 341,321
parameters respectively; the register-attention baseline has 230,658. They are
small and comparable, not exactly parameter matched.

The default compositional immediate decoder predicts three base-16 digits and
reconstructs exactly one signed 12-bit value. A parallel 12-bit decoder reproduces
Experiment 4/5. A separate autoregressive GRU bit decoder constructs 12 bits.
No arbitrary runtime constant table or hidden constant operation exists.

A no-provenance condition removes creation/dependency/provenance pathways while
retaining contents. A feedforward condition removes persistent GRU updates.
These are architectural ablations, not programmed recurrent circuits.

Explicit tests verify that a random value-observation permutation permutes all
three pointer logits equivariantly and leaves operation/hidden outputs unchanged.
Closed-loop permutation tests independently decode handles after permutation.

## 6. Training and fair-comparison protocol

Primary controllers use seeds 0/1/2, AdamW at `1e-3`, cosine decay to 5%, weight
decay `1e-4`, batch 16, gradient clipping 1.0, and 35 epochs. The short-to-long
curriculum caps dataflow trajectories at 32 actions for epochs 0–4 and 64 for
epochs 5–9. Every model sees the same scenario order. Dataflow runs consume
1,179,235 verified step presentations, more than register runs because PHI and
RETURN are explicit. Full histories record updates, presentations, validation
action fields, and a fixed 32-task closed-loop probe.

The original register baseline is reproduced by the unmodified Phase 0 rollout,
which matches Experiment 5's reported means. The added critical split is also
run with all three original scratch register checkpoints. Deterministic dataflow
execution is a correctness control, not a learned baseline.

Low-data runs use the same schedule with the first 64 or 256 scenarios. Constant,
provenance, persistent-state, and chunk conditions are isolated rather than
combining every possible improvement. No DAgger, reward optimization, search,
or distillation is included in the primary numbers.

## 7. Learned execution results

The generated authoritative tables are in `results/summary.md`. Three-seed means
± sample standard deviations are:

| Controller | Test exact action | Test success | OOD success | Original composition | Critical composition | Permuted test |
|---|---:|---:|---:|---:|---:|---:|
| Experiment 5 scratch register | 69.99% ± 1.67 | 3.82% ± 1.67 | 3.39% ± 0.69 | 0% | recorded separately | N/A |
| Dataflow categorical | 73.07% ± 0.30 | 2.26% ± 0.60 | 1.82% ± 0.45 | 0% | 0% | 2.26% ± 0.60 |
| **Dataflow pointer** | **89.19% ± 1.08** | **14.76% ± 3.84** | **11.55% ± 3.28** | 0% | 0% | **14.76% ± 3.84** |
| Deterministic dataflow | N/A | 100% | 100% | 100% | 100% | 100% |

All three Experiment 5 scratch register seeds also score 0% on the critical
split (`results/register_critical.json`).

The pointer model's test source accuracies are approximately 90–92%, with
operation accuracy around 98–99%. The categorical model's execution is near or
below the old register baseline. Destination errors are eliminated structurally
in both dataflow models; only pointer attention substantially improves source
binding and closed-loop execution. Paired execution intervals exclude zero for
pointer versus scratch and include zero for categorical's test difference.

Pointer OOD seed-0 successes are 21.88% for register ABI shifts, 10.94% for
unfamiliar values, 6.25% for longer horizons, 25.00% for memory layouts, 23.44%
for paraphrases, and 0% for held-out compositions. Actual per-step dense random
handle bijections leave every pointer seed's success exactly unchanged; categorical
means fall from 2.26%/1.82% to **0.35%/0.78%** on test/OOD. This is stronger than
observation-order equivariance: VM definitions, dependencies, actions, and source
identities are all relabeled while preserving semantics. Test success by dataflow
reference horizon is 9.26% (1–8), 8.33% (9–24), 26.42% (25–48), 19.12%
(49–96), and 20.00% (97–192; only five scenarios). These rates do not establish
general long-horizon reliability.

Across three pointer test runs, first divergences include 495 wrong value
identities, 25 wrong constants, and 24 other wrong operations; destination errors
are structurally absent. Mean invalid-action frequency is 0.36%, versus 1.05%
for categorical dataflow. Mean first divergence is 3.44/5.08/4.69 actions by
seed, later than categorical's roughly 2.05–2.13. However, **72.40%** of pointer
test tasks still HALT incorrectly. First reference mismatches and eventual
premature termination are separate measurements.

A representative pointer add3 failure selects the correct ADD but chooses wrong
input values, creates a new value, performs another ADD, and HALTs with wrong
RETURN state. Unlike the register baseline, there is no wrong destination to
blame. The trace stores every live handle, content, creation operation,
dependency, predicted action, and created value.

### 7.1 Ablation and sample-efficiency results

Primary conditions have three seeds; isolated ablations/low-data runs use seed 0
and are explicitly not multi-seed estimates.

| Condition | Seeds | Test action | Test constant | Test success | OOD success | Composition/critical |
|---|---:|---:|---:|---:|---:|---:|
| Pointer, full data | 3 | 89.19% ± 1.08 | 97.58% | **14.76% ± 3.84** | **11.55% ± 3.28** | 0% / 0% |
| No provenance/dependencies | 1 | 18.77% | 97.58% | 8.85% | 5.47% | 0% / 0% |
| Feedforward, no persistent state | 1 | 83.87% | 97.40% | 4.17% | 5.99% | 0% / 0% |
| Legacy parallel bits | 1 | 90.64% | 97.06% | 15.10% | 17.45% | 0% / 0% |
| Autoregressive bitwise | 1 | 90.55% | 97.23% | 15.10% | 13.28% | 0% / 0% |
| Chunk objective, AR execution | 1 | 88.12% | 97.75% | 18.23% | 13.28% | 0% / 0% |
| Pointer, 64 scenarios | 1 | 6.04% | 59.34% | 0% | 0% | 0% / 0% |
| Pointer, 256 scenarios | 1 | 70.35% | 95.16% | 2.08% | 0.52% | 0% / 0% |
| Categorical, 256 scenarios | 1 | 37.71% | 96.19% | 1.04% | 0.26% | 0% / 0% |

No-provenance test first/second-source accuracy falls to 12.51%/29.43%, showing
that contents alone are insufficient when equal values have distinct identities.
Persistent state materially helps. Constant decoders all reach about 97% test
constant accuracy; none establishes a functional execution advantage. Legacy
bits have higher seed-0 OOD but lower test than compositional digits, while
bitwise adds parameters and training time. Dataflow sample efficiency remains
low in absolute execution despite improved action accuracy.

## 8. VLA-inspired computational action decoder

### 8.1 Structured autoregressive and multi-action decoding

The autoregressive decoder predicts one action, executes it, and observes exact
state before the next action. The chunk action expert predicts up to 2, 4, or 8
structured actions before replanning. This is autoregressive within a chunk, not
continuous regression of opcode or handle numbers.

A chunk may refer to a value produced earlier in that chunk. During generation,
that value is a placeholder with a deterministic future handle and predicted
creation/dependency metadata but unknown zeroed content. Dependency contents of
such placeholders are also hidden during training. Memory is considered unknown
after an in-chunk STORE. BRANCH, STORE, and HALT end generation so their actual
outcomes can be observed.

Each generated chunk is validated on an isolated exact clone to measure full
validity. Open-loop execution then commits the whole generated prefix;
receding-horizon conditions commit one or two actions and discard the rest.
Faults and termination end execution. The hidden state restored after a short
commit is the state corresponding to that prefix, not the end of the discarded
chunk. Metrics include generated/action validity, chunk calls, action-head
passes, early boundaries, chunk-generation latency, and rollout latency with
and without diagnostic validation.

### 8.2 Measured chunk findings

All rows use the same seed-0 chunk-trained checkpoint on 192 test tasks.
“Validity” means exact executable dependencies/memory safety, not task success.
Rollout time excludes the isolated full-chunk diagnostic pass in the rightmost
column; failures often finish early, so these are not successful-task latencies.

| Generated chunk / committed prefix | Test success | Full chunk validity | Action-head forwards | Rollout without validation |
|---|---:|---:|---:|---:|
| 1 / 1 (autoregressive) | **18.23%** | 99.65% | 7,109 | 29.97 ms/task |
| 2 / 2 | 5.73% | 97.48% | 5,729 | 24.30 ms/task |
| 2 / 1 | **18.23%** | 99.62% | 12,472 | 56.85 ms/task |
| 4 / 4 | 2.08% | 92.48% | 4,691 | 19.20 ms/task |
| 4 / 1 | **18.23%** | 99.29% | 18,614 | 77.43 ms/task |
| 4 / 2 | 5.73% | 96.49% | 8,908 | 36.76 ms/task |
| 8 / 8 | 2.08% | 87.28% | 4,137 | 17.17 ms/task |
| 8 / 1 | **18.23%** | 99.13% | 21,908 | 90.42 ms/task |
| 8 / 2 | 5.73% | 96.26% | 10,819 | 44.02 ms/task |

Open-loop chunks make larger semantic mistakes: success drops from 18.23% to
5.73% with two committed actions and 2.08% with four/eight. Commit-one restores
exactly the autoregressive successes but increases generated action-head work
and latency. Every critical-composition chunk condition scores 0%. Open-loop
rollouts are shorter partly because they fail earlier, so their lower aggregate
time is not an efficiency victory. The tested VLA-inspired chunking hurts
execution and does not improve generalization.

### 8.3 Discrete denoising scope

Optional discrete denoising was not implemented after the primary and bounded
chunk comparisons. No continuous flow-matching result, denoising iteration
count, or diffusion advantage is claimed. Opcode/pointer indices were never
rounded from continuous outputs.

## 9. RV32I lowering

### 9.1 Static programs

The backend assigns every static input/definition an isolated spill slot at
`0x6000`, uses three explicitly allocated physical temporaries, and reserves
x31/x28 as spill/result base registers. This is conservative all-spilled
register allocation. It handles arbitrary benchmark SSA sizes without claiming
optimal register use.

Loads/stores to task memory retain exact little-endian semantics. CONST, ALU,
signed LT, shifts, EQ expansion, SELECT, RETURN, BRANCH, and HALT are lowered.
PHI nodes become predecessor-edge copies. Two-phase scratch copies preserve
parallel PHI semantics, including cycles. Branch offsets are resolved after all
instruction expansions. Task memory at `0x5000`, internal spills, and RETURN
results at `0x7000` are separate.

The measured suite passes **193/193** programs: all 64 original held-out
compositions, all 64 critical compositions, 64 other randomized scenarios, and
synthetic SELECT. Physical temporaries are randomized. Both VMs fault on the
invalid-memory test. Execution counts need not match because EQ, SELECT, PHI,
and control edges expand to multiple RV32I words.

### 9.2 Neural-generated traces

Successful neural action streams are separately converted to same-input
unrolled SSA traces. Runtime handles become static references; resolved branches
are omitted; PHI values become copies; RETURN/HALT are retained. The unrolled
program is run in both the dataflow VM and Unicorn. **34/34 successful seed-0
pointer test traces match**, including popcount, copy, array/count loops, and
seen compositions. This tests actual generated arithmetic/memory/output on
RV32I, but is not reusable loop-program synthesis. Static programs with
unresolved loops are covered by the suite above. Raw traces/counts are in
`results/neural_rv32_traces.json`.

## 10. Compute, memory, and reproducibility

The core controllers need no foundation model. Cached Experiment 5 token states
are used only to diagnose the existing token checkpoints. CPU/MPS training and
inference are measured by `nde.benchmark`; CPU was not chosen by assumption.
Peak process RSS uses `resource.getrusage`. Three-seed pointer/categorical mean
training time is 764.7/640.3 seconds. Seed-0 pointer/categorical training peaked
at 2,039/1,812 MiB; the bitwise run peaked at 2,125 MiB. Pointer evaluation
peaked below 1.1 GiB. Dataflow's larger live token set and extra PHI/RETURN steps
make it more expensive than the 0.23M register controller.

The isolated two-epoch, 72-scenario device benchmark measured:

| Device | Training time | Single neural step | Peak RSS |
|---|---:|---:|---:|
| CPU | **14.33 s** | **669.5 μs** | **535 MiB** |
| MPS | 371.76 s | 14,800.5 μs | 2,726 MiB |

CPU is about 25.9× faster for this small training workload and 22.1× for the
single-step benchmark. MPS dispatch/allocator overhead dominates; primary
controllers used CPU. Maximum measured process RSS remains comfortably below
12 GB. The deterministic dataflow reference solves **768/768** val/test/OOD/
critical tasks, averaging 46.52 actions and 111 μs/task. Execution reliability,
not computational efficiency, is dataflow's measured advantage.

Run `bash experiments/neural_dataflow_execution/reproduce.sh`. It skips existing
runs and regenerates data/tests, oracle analysis, primary seeds, isolated
ablations, chunks, device/backend checks, and tables. `results/metrics.json`
records configurations, hashes, histories, per-run metrics, aggregates, and
exploratory paired scenario-cluster bootstrap intervals. Only three primary
seeds and sparse per-family successes limit statistical certainty.

## 11. Limitations and negative results

1. **Composition remains the central failure.** Zero success across all primary
   seeds on both held-out suites means reliable primitives do not imply new complete algorithms.
2. **Task labels are structured.** Component/ABI tokens identify known algorithm
   stages. This is not unconstrained language or open-ended program synthesis.
3. **Targets are not step-equivalent.** PHI/RETURN add supervision and execution
   work. Removing destination is a legitimate interface advantage, but not a
   pure learned-policy comparison.
4. **Small models and three seeds.** Family-level rates and ablations are coarse.
   Bootstrap intervals cannot create evidence where success counts are zero.
5. **Constants are signed 12-bit.** Exact 32-bit values exist, but arbitrary
   32-bit constants must be constructed through operations; no wide-constant
   benchmark is claimed.
6. **All values remain live to the 256-action bound.** Learned garbage collection
   and very long streaming computations are not tested.
7. **Backend allocation is conservative.** All-spilled SSA is correct but not an
   optimized hardware register allocator. Neural trace lowering is same-input
   unrolling and is reported separately.
8. **Chunking is bounded and discrete.** No discrete diffusion, execution reward,
   DAgger, or search improvement is claimed without a run.
9. **No new Qwen conditioning ablation.** The optional foundation-model pathway
   was deliberately excluded from the core; Phase 0 uses cached token states only.
10. **RSS is process memory.** It is not a complete unified-memory allocation
    profile. Warm inference timings are for this small benchmark.

## 12. Final research assessment

### 1. Did operand selection causally explain previous failures?

Yes, in substantial part. Closed-loop source/destination/immediate interventions
raise execution dramatically while operation-only injection does not. The
all-operand versus all-field gap and remaining premature HALTs show that operand
binding does not explain every failure.

### 2. Does automatic value allocation improve execution?

It removes destination errors by construction, but categorical dataflow seed 0
does not improve over the register baseline. Allocation alone is not sufficient.
The strong pointer condition combines allocation with content-sensitive source
binding.

### 3. Does pointer attention improve source-value binding?

Yes in this benchmark. Three-seed pointer execution is 14.76% versus categorical
2.26%, with about 89% versus 73% exact-action accuracy. The paired pointer versus
scratch test/OOD intervals exclude zero. This is evidence for value-sensitive
binding, not merely destination removal.

### 4. Does the model robustly maintain value identity through long computations?

It is robust to both observation-order permutations and actual random handle
bijections, with exactly unchanged test/OOD success in every pointer seed.
Categorical performance collapses under the latter. Pointer maintains identity
well enough for nonzero loop and
memory success, but low long-horizon success and zero composition show that this
is not robust general algorithmic identity tracking.

### 5. Can it handle loops and mutable memory without hidden oracle assistance?

The VM and backend handle them exactly. The learned pointer model has nonzero
popcount, array, find, count, and copy success in actual closed-loop execution.
No reference next action is available online. Nevertheless, many loops fail and
critical compositions score zero.

### 6. Does dataflow execution generalize to unseen algorithm compositions?

No. Every pointer and categorical seed scores zero on both original and critical
held-out suites. This negative result prevents a claim of compositional algorithm
acquisition.

### 7. Can generated computations execute correctly on RV32I?

The static dataflow programs lower exactly on 193/193 differential cases,
including loops, mutable memory, PHI, and held-out compositions. Successful
neural traces are separately unrolled and checked; unrolled same-input success
is not presented as reusable loop synthesis.

No in the tested model. Open-loop two-action commits reduce success from 18.23%
to 5.73%; four/eight reduce it to 2.08%. Commit-one recovers autoregressive
success only by generating and discarding more actions, with higher latency.
Chunking also fails every critical composition. High validity is not coherence.

### 9. Is discrete denoising useful for computational actions?

Not established. It was optional and not implemented after the bounded primary
work; no continuous rounding surrogate was substituted.

### 10. Does dataflow bring Reflex closer to native neural hardware control?

Yes as an execution interface: the seed-0 pointer controller materially improves
native closed-loop execution and exact backend composition without text. No as
a solved foundation for general computation: unseen complete algorithms remain
unreliable and computational cost increases.

### 11. What is the most significant remaining obstacle?

Closed-loop stage/subgoal coherence and recovery after the first wrong binding.
The oracle shows binding is causal, while zero composition and incorrect HALT
show that better local pointers do not supply algorithm-level credit assignment.

### 12. What should Experiment 7 investigate?

Keep the exact dataflow VM and pointer heads. Use one loop primitive and the
critical composition, with executable subgoal supervision and closed-loop DAgger
on actual divergent states. Train counterfactual source/branch corrections where
an oracle is well-defined, and use final functional rewards/search only as
separate ablations. Remove component identity tokens in a controlled condition
so execution grounding is tested independently of stage labels. Pre-register
critical-composition success and recovery rate as primary metrics, and require
any multi-action or pretrained-context condition to beat the same dataflow
controller under equal execution feedback.
