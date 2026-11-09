# Experiment 3: Preserving Programmed Execution While Learning

## Executive result

**The critical success criterion was not met.** Frozen programmed cores can
preserve their original behavior perfectly, but none of the residual or gated
controllers learned the new execution capabilities. Across three seeds, additive
residual, gated residual, combined distillation/DAgger, and low-data variants all
retained **100% original OOD success** and acquired **0/60 reachable new OOD
long-horizon tasks**.

Full fine-tuning acquired one such task in one seed (0.56% mean acquisition), but
original OOD retention was 0%. A standalone GRU acquired none. The deterministic
reference retains and acquires everything.

This is a negative result for learning new behavior through the tested residual
architecture, not for the frozen programmed primitive itself.

## 1. Experimental design

The work reuses Experiment 2's raw-state environment and programmed controller
without modifying previous files. There are two linked benchmarks:

1. **Retention:** the original Experiment 2 raw-state syscall suite.
2. **Acquisition:** new tasks containing operations the original output head and
   recurrent FSM cannot perform:
   - `copy`: `LW x24,0(x21)` followed by `SW x24,0(x25)`;
   - `bwrite`: write recovery using `BLT`, `BEQ`, and `JAL`, including compound
     `EINTR → partial → success` and `partial → EINTR → success` outcomes;
   - new two-operation compositions and three-operation OOD horizons.

The original controller has only ADDI/ADD/SUB/ECALL outputs and no new-operation
goal transitions. It cannot perform the reachable new skills.

### Data

| Extended split | Scenarios | Verified executed steps |
|---|---:|---:|
| Train | 512 | 9,082 |
| Validation | 128 | 2,289 |
| Test | 192 | 3,342 |
| OOD | 192 | 4,690 |

Final learned-model closed-loop comparisons use the first fixed 64 scenarios per
split to bound 96-step failure rollouts. The OOD subset consists of long-horizon
triples. Sixty of these 64 actually reach a new operation; four exit on a valid
terminal error first. **Acquisition is scored over those 60, not early exits.**
The full 192-scenario deterministic control is also retained.

Every reference instruction was executed and every final result verified. Copy
verification checks actual LW/SW source/destination behavior; write verification
tracks compound stateful outcomes. Dataset hashes are in `results/data/manifest.json`.

## 2. Phase 1: diagnosing the hybrid collapse

I reran programmed hybrid training for ten instrumented epochs on the original
benchmark. Each epoch measured teacher-forced exact-word accuracy, a 32-scenario
closed-loop probe, module weight deltas, last-batch gradient norms, hidden
activation fractions, base/trained hidden divergence, and first action divergence.
Final test/OOD evaluation was also run.

Ablations were full tuning, frozen core/output-only, LR `1e-4` plus weight-distance
regularization (coefficient 0.1), and CE plus programmed-policy distillation.

| Variant | Epoch-1 word acc. | Epoch-1 probe success | Final word acc. | Final OOD success | Epoch-1 transition ΔL2 |
|---|---:|---:|---:|---:|---:|
| Full, LR 0.003 | 30.86% | 0% | 33.13% | 0% | 1.412 |
| Output only | 100% | 100% | 100% | **100%** | 0 |
| Small LR + distance | 38.71% | 3.13% | 27.55% | 4.69% | 0.063 |
| CE + distillation | 36.44% | 0% | 29.20% | 0% | 1.405 |

Additional measurements:

- Full tuning had zero event-layer gradient norm and transition gradient norm
  13.68. Its hidden states became 97.07% exact zero, with no exact-one entries.
- Distillation produced a transition gradient norm of 1004.61 and similarly
  collapsed hidden states; its preservation loss was not a stabilizer.
- Small-LR/distance still diverged despite the much smaller transition edit.
- Full, small-LR, and distillation variants all diverged from the programmed
  action at **instruction 1 in all 32 probes**. Output-only had no divergence.
- Mean hidden L2 divergence after one epoch was 1.18 full, 1.39 small-LR, 1.14
  distillation, and exactly zero output-only.

**Interpretation:** recurrent-core interference and saturation are primary.
Teacher-forcing/closed-loop distribution mismatch is not sufficient to explain
the collapse, because output-only training uses the same teacher-forced states
without any probe degradation. Small recurrent changes at clamp boundaries can
be behaviorally catastrophic even when weight distance is small. These findings
are specific to the clamped cell and tested regularization strengths.

![Collapse diagnostics](results/diagnostics.png)

## 3. Residual architecture

The new learned pathway is a standard 64-unit `GRUCell` over the 70-value raw
observation. The programmed base remains frozen.

- **Residual logits:** `final = programmed + learned`, with the learned 117-way
  field head zero-initialized.
- **Gated residual:** `final = programmed + sigmoid(gate) * learned`, also with
  a zero-initialized learned head.

Both exactly reproduce the programmed logits at initialization; tests verify
tensor equality. The base cannot be bypassed by a learned standalone path. The
full extended model maps old field weights into nine opcode classes, with new
classes initially suppressed. Output-only freezes all event/transition weights.

The 117 outputs represent nine opcodes, three 32-way registers, and 12 signed
immediate bits. There is no whole-word codebook.

## 4. Training objectives and budgets

Full acquisition training uses all 512 original and 512 new scenarios for 50
epochs, batch 32. LR is 0.001 for extended/full/residual/gated models and 0.003
for the ordinary GRU. Low-data runs retain all 512 original scenarios but use
64 or 256 new scenarios.

Objective conditions:

- **CE:** ordinary teacher-forced field loss on original and new sequences.
- **DAgger:** CE plus nine rounds of model-visited trajectory aggregation on
  copy/branch programs; each run aggregates 540 states with deterministic PC-map
  expert labels.
- **Combined:** acquisition CE on new/aggregated states and behavior
  distillation on original states, with the same DAgger rounds.

All main conditions have three seeds and final-checkpoint evaluation. There was
no test-based checkpoint selection.

## 5. Retention versus acquisition

Values are three-seed means over the fixed OOD subset. “Acquisition” is complete
success on the 60 tasks that reach previously unavailable instructions.

| Condition | Original OOD retention | New OOD acquisition | New OOD exact word | Mean new OOD steps |
|---|---:|---:|---:|---:|
| Original frozen programmed | **100%** | 0% | 12.35% | 90.50 |
| Ordinary supervised GRU | 0% | 0% | 5.61% | 96.00 |
| Fully fine-tuned programmed | 0% | **0.56% ± 0.96** | 22.14% | 95.54 |
| Frozen core, trained output | **100%** | 0% | 12.35% | 90.50 |
| Residual CE | **100%** | 0% | 12.35% | 90.50 |
| Gated CE | **100%** | 0% | 12.35% | 90.50 |
| Residual combined | **100%** | 0% | 12.35% | 90.50 |
| Gated combined | **100%** | 0% | 12.35% | 90.50 |
| Residual DAgger | **100%** | 0% | 12.35% | 90.50 |
| Deterministic reference | **100%** | **100%** | 100% | 24.43 (full 192) |

Full fine-tuning's one acquisition success occurred in seed 1; seeds 0/2 acquired
none. No frozen-base method learned a copy or branch-write OOD task. Residual
weight norms changed, so this is not an untrained-output bookkeeping artifact:
the learned corrections simply never produced a correct new closed-loop program.

![Retention versus acquisition](results/retention_acquisition.png)

### Low-data acquisition

| New scenarios | Residual combined retention / acquisition | Gated combined retention / acquisition |
|---:|---:|---:|
| 64 | 100% / 0% | 100% / 0% |
| 256 | 100% / 0% | 100% / 0% |
| 512 | 100% / 0% | 100% / 0% |

There is no sample-efficiency trend in acquired execution because acquisition
never emerges. Original retention is independent of new-data count due to the
frozen base.

![Low-data acquisition](results/data_efficiency.png)

### Learning curves and gate behavior

Old teacher-forced exact-word accuracy stays at 100% for residual models. New
exact-word accuracy plateaus; combined objectives and aggregation do not change
final OOD predictions enough to acquire a skill.

![Learning curves](results/learning_curves.png)

The gate does not learn meaningful routing. On valid original and new OOD
trajectories its mean is constant within each seed: 0.9691, 0.9677, and 0.9706,
with zero measured variance over the probed states. It becomes almost always-on
rather than selecting familiar versus novel behavior. Distillation prevents this
from damaging old tasks, but does not produce new ones.

## 6. Failure traces

`results/failure_traces.json` contains twelve fixed-order new OOD failures with
raw observations, expected/predicted fields, words, all logits, GRU/base hidden
states, PCs, and execution events.

In `ood-0000` (`copy → write → read`), the combined residual should begin with
`LW x24,0(x21)` and then `SW x24,0(x25)`. It instead emits `ADDI x0,x0,0`
repeatedly, never performs the copy or invokes a syscall, and reaches the 96-step
limit. This is a failure to acquire the first new action, not a late recovery
error. Other early-terminal traces are excluded from the acquisition denominator.

## 7. Compute, memory, and latency

Phase 1 diagnostics took 193.94 s and peaked at 670 MiB. Early main-grid MPS runs
experienced system memory pressure and swapping, so the remaining runs and all
final inference comparisons were moved to CPU. Devices are recorded per training
run; timings across devices should not be compared as controlled benchmarks.

- Peak main training RSS was 1,176 MiB (gated combined MPS); CPU low-data runs
  peaked around 249–253 MiB.
- Full 50-epoch MPS runs took approximately 73 s output-only, 106 s full, 137 s
  GRU, 141–150 s residual, and 188–196 s gated/combined pilots.
- CPU residual combined took 16.0–16.3 s, gated combined 18.7–18.8 s, and DAgger
  14.7–15.0 s for 512 new scenarios.
- CPU low-data residual/gated runs averaged 7.66/8.92 s at 64 scenarios and
  14.00/14.28 s at 256.
- Final CPU inference per recurrent step was 33 µs full, 47 µs GRU, 54 µs
  residual, 60 µs gated, and 33 µs output-only.

The deterministic full new-OOD evaluation averaged 512 µs per complete scenario
including emulation. This is not directly comparable to a neural-head-only step.
No accuracy advantage over deterministic execution was found.

## 8. Critical criterion audit

1. **At least 95% original OOD retention:** met by frozen output, additive
   residual, and gated residual (100%); failed by full tuning and ordinary GRU.
2. **Learn capabilities the base cannot perform:** not met by any frozen-base
   hybrid. Full tuning's isolated 1/60 success does not preserve retention.
3. **Generalize to held-out compositions:** not met. All frozen-base hybrids
   acquired 0/60 long-horizon reachable OOD tasks, at every data size.

Therefore Experiment 3 is a **negative hybrid-learning result**. The programmed
primitive is reliable only while frozen; the tested gradient-based residual
mechanisms did not add capabilities.

## 9. Limitations

- The negative result applies to one standard-GRU residual size, field-head
  factorization, LR schedule, and task family. It does not prove residual
  learning is impossible.
- The mixed two/three-operation sequences are difficult, and exact field
  supervision offers no execution reward. A skill-specific modularity result
  might differ.
- DAgger uses a static PC-map expert on copy/branch programs and only 540
  aggregated states per run. It is not a general raw-state recovery oracle.
- Distillation strength and distance regularization were single settings, not
  tuned hyperparameter sweeps.
- Final learned closed-loop subsets are 64 scenarios; full deterministic results
  use 192. Acquisition denominators are explicitly reported.
- Device pressure forced mixed MPS/CPU training, so training-time comparisons
  across all runs are descriptive rather than controlled.

## 10. Recommendation for Reflex

**Do not integrate these residual weight-programmed execution primitives as a
learnable core in main Reflex yet.** A frozen, verified primitive library may be
useful for fixed syscall protocols, and structured field decoding remains useful
for avoiding a closed instruction codebook. However, the current primitive does
not support gradient-based capability growth, and deterministic code dominates
it for the known protocol.

A different architecture is needed: route new goals to **independently trained,
skill-specific modules** with separate output heads, rather than adding a shared
GRU correction to every frozen-base logit. Train copy and branch recovery as
separate skills first, freeze them, then learn a discrete/router-level composition
policy. A minimal next experiment should require successful single-skill learning,
95% regression retention after adding each skill, and zero-shot execution of a
held-out three-skill composition. If independent modules cannot achieve that,
weight-programmed execution should remain a deterministic/verified side component
rather than a trainable Reflex substrate.
