# Experiment 2: Raw-State Recurrent Execution Control

## Executive summary

Experiment 2 removed Experiment 1's PC-slot and protocol-status inputs and moved
to a 33,984-parameter recurrent controller with structured RV32I field outputs.
The directly programmed recurrent network achieved **100% success on 192 test
and 192 OOD scenarios**, including relocated PCs, unseen buffer layouts,
held-out operation pairs, retries, and short writes. It uses no training data.

The learned results were substantially weaker. After 100 epochs, random
baselines had **0% test and OOD end-to-end success** in all three seeds. Hybrids
averaged **2.78% test and 1.56% OOD success**, despite approximately 47.6%/47.1%
teacher-forced exact-instruction accuracy. Programmed initialization therefore
did **not** turn into reliable supervised recurrent execution under the shared
optimization budget. It started perfectly, then degraded sharply during training.

The deterministic reference also achieved 100%. Experiment 2 demonstrates that a
raw-state recurrent FSM can be compiled into neural weights, but not that weight
programming scales to general-purpose learned CPU control.

## 1. Changes from Experiment 1

| Property | Experiment 1 | Experiment 2 |
|---|---|---|
| State input | PC-slot one-hot, operation/status one-hots | Raw registers, relocated PC, memory, signed result, execution flags |
| Temporal model | Feed-forward ReLU | 128-state clamped recurrent network |
| Task | One service followed by exit | Two interleaved services followed by exit |
| Output | 13 structured action templates | Opcode, three register fields, and 12 immediate bits |
| PC | Fixed base, slot revealed | Randomly relocated; no slot/phase input |
| Programmed parameters | 7,597 | 33,984 |
| Full-data baseline OOD success | 100% | **0%** |
| Programmed OOD success | 100% | **100%** |
| Trained hybrid OOD success | 100% | **1.56% mean** |
| Deterministic OOD success | 100% | 100% |

The important positive control is that raw-state programming still works. The
important negative result is that removing protocol shortcuts makes supervised
sequence learning and programmed initialization much less effective.

## 2. Benchmark

### 2.1 Execution loop

Every neural rollout performs:

```
raw task tokens + CPU observation + recurrent hidden state
    → opcode/register/immediate logits
    → one assembled RV32I/ECALL instruction
    → Unicorn execution or deterministic ecall service
    → new raw observation and recurrent hidden state
```

There is no call to the reference controller during neural inference. The task
representation contains only one-hot goal tokens for the two desired operation
names. It does not encode the next action, protocol phase, or syscall outcome.

### 2.2 Raw observation

The 60-value input contains:

- all 32 GPRs with invertible numeric scaling;
- raw relocated PC;
- eight bytes at the preserved buffer pointer and eight at PC, with validity;
- signed previous syscall result as an unnormalized number;
- `last_ecall` and execution-fault flags;
- two three-class operation goal tokens.

There are no partial/full/success/EINTR categories, PC slots, operation-phase
IDs, correct-action labels, or hand-computed register differences in the input.
Task-argument registers use a 0–511 numeric scale and other registers full
uint32 scaling; both transformations are invertible and shared by all models.

### 2.3 Tasks and outcomes

Tasks contain two operations from `read`, `write`, and `close`, followed by exit.
The controller prepares `a0–a2` and `a7`, invokes services, handles results, and
can execute pointer `ADD` and remaining-count `SUB` for partial writes. A neural
no-op gateway separates successful operations. `EINTR` retries are required for
read/write; close errors are terminal. Reads and writes access sandbox memory.

Training pairs are `(read,read)`, `(read,write)`, `(write,write)`, and
`(write,close)`. `(write,read)` and `(read,close)` are strictly held out in the
first half of OOD. This tests recombination of known operations, not discovery of
new services.

| Split | Scenarios | Executed reference steps |
|---|---:|---:|
| Train | 512 | 6,491 |
| Validation | 128 | 1,630 |
| Test | 192 | 2,486 |
| OOD | 192 | 2,437 |

Training PCs are `0x2000/0x3000/0x4000`; OOD uses `0x1800/0x2800/0x4800`.
OOD also uses disjoint pointers, lengths (3/5/31/63/257), fds, randomized
registers/memory, and outcome combinations. Every reference instruction and
final outcome was executed and verified before inclusion. Hashes are recorded in
`results/data/manifest.json`.

The immediate study separately executes ADDI, ADD, SUB, LUI, LW, SW, BEQ, and
BNE, including loads/stores and signed branch offsets. The recurrent syscall
benchmark itself does not require a conditional-branch instruction; this is a
scope limitation.

## 3. Architecture and direct programming

The recurrent update is:

\[
e_t = \operatorname{clip}_{[0,1]}(W_e x_t+b_e),\qquad
h_t = \operatorname{clip}_{[0,1]}(U e_t+W h_{t-1}+b).
\]

Field heads map each 128-value hidden state to four opcodes, three 32-way
register selections, and 12 two's-complement immediate bits. All neural
conditions have identical architecture and 33,984 parameters. The action space
is not a whole-instruction codebook.

The direct programmer assigns 89 recurrent states. Sixteen event units include
raw-result detectors for positive, negative, `remaining-result`, retryability
(`result+5`), and goal-token pass-throughs. Recurrent matrix rows implement
clamped Boolean transitions over previous states and these events. Output rows
encode RV32I fields for argument setup, syscalls, retry, partial recovery,
inter-operation no-op, and exit. Initial transitions are inhibited once any
recurrent state is active, so persistent goal tokens do not restart the task.

No gradients, optimizer, data fitting, or privileged observations are used by
`construct_programmed`. The computation still encodes a known protocol; what is
new relative to Experiment 1 is that protocol state lives in recurrent weights
and outcome predicates are computed by neural units from raw values.

## 4. Training and controls

Random baseline and hybrid use identical AdamW settings: LR 0.003, weight decay
0.0001, batch 32 sequences, 100 epochs, and full backpropagation through each
sequence. Full runs use 1,600 updates and 649,100 step presentations. Low-data
runs use the first fixed 32 or 128 training scenarios. All reported evaluations
use final checkpoints, not test-selected checkpoints.

Controls are an untrained random recurrent network and the deterministic
reference field sequence. Three seeds were run for every supervised condition
and data limit. Final held-out traces were not used to change weights.

## 5. Raw-state execution results

### 5.1 Full data

Trained entries are three-seed means. Task success requires the correct final
machine/service outcome, not merely plausible per-step fields.

| Condition | Test exact word | Test success | OOD exact word | OOD success | OOD recovery | Held-out pairs |
|---|---:|---:|---:|---:|---:|---:|
| Random untrained | 0% | 0% | 0% | 0% | 0% | 0% |
| Baseline | 27.76% | **0%** | 28.27% | **0%** | 0% | 0% |
| Programmed, no training | 100% | **100%** | 100% | **100%** | **49/49** | **100%** |
| Hybrid after training | 47.59% | **2.78% ± 4.81** | 47.08% | **1.56% ± 2.71** | 4.08% mean | 0% |
| Deterministic | N/A | **100%** | N/A | **100%** | **49/49** | **100%** |

The baseline always reaches the 48-step safety limit without completing. The
programmed model averages 12.69 executed instructions per successful OOD task.
Hybrids average 39.67 OOD steps and only seed 0 terminates (23 steps); its 9/192
OOD successes all come from that seed. The other hybrids hit the 48-step limit.
The hybrid's higher teacher-forced accuracy is misleading: a single wrong field
can prevent syscall invocation, and most hybrid rollouts do not implement the
required invocation sequence.

![Recurrent learning curves](results/learning_curves.png)

The hybrid learning curves begin at 100% validation exact-word accuracy and then
fall sharply. Under the fixed LR, supervised training damages the constructed
circuits. Later recovery in field accuracy does not restore robust execution.

### 5.2 Data efficiency

| Training scenarios | Baseline OOD success | Hybrid OOD success | Baseline OOD word | Hybrid OOD word |
|---:|---:|---:|---:|---:|
| 32 | 0% | 0% | 25.65% | 36.01% |
| 128 | 0% | 0% | 25.65% | 44.21% |
| 512 | 0% | 1.56% | 28.27% | 47.08% |
| Programmed, 0 | N/A | **100% direct construction** | N/A | **100%** |

![Data efficiency](results/data_efficiency.png)

Direct programming eliminates the training data requirement for this fixed
controller family. However, programmed initialization followed by supervised
training does **not** provide the low-data OOD advantage seen in Experiment 1.
This is a negative H2-style result for recurrent execution learning.

## 6. Immediate decoding and executed instruction success

Three decoders share operation/register trunks and use no whole-word codebook:

- **Bitwise:** 20 two's-complement immediate bits.
- **Hierarchical:** sign classification followed by 20 magnitude bits.
- **Field:** categorical selection among immediate values observed in training.

Each assembled word was executed in Unicorn. `Execution success` compares the
resulting registers/PC/relevant store outcome with the reference, and can exceed
exact-word accuracy when different words have equivalent effects. All models
trained for 100 epochs on three seeds.

| Immediate decoder | Seen exact word | Validation exact word | Validation execution | OOD exact word | OOD execution |
|---|---:|---:|---:|---:|---:|
| Bitwise | 100% | **91.41%** | **91.41%** | **34.24%** | **50.13%** |
| Hierarchical sign/magnitude | 67.19% | 41.67% | 57.03% | 24.61% | 42.71% |
| Categorical immediate field | 100% | 71.09% | 77.08% | 24.61% | 40.89% |

![Immediate decoders](results/immediate_decoders.png)

Hierarchical sign/magnitude decoding was worse, including on seen training
words. Categorical fields cannot represent unseen immediate values. Bitwise
decoding is best, but its OOD exact accuracy remains low: ADD/SUB register
composition is approximately 97–98%, while LUI is 0% and immediate/branch/memory
operations are mostly wrong. Structured decoding therefore helps relative to a
closed representation, but does not solve numerical extrapolation.

The primary experiment did not include a closed whole-word recurrent control,
so these data do not isolate structured decoding as the cause of the programmed
controller's 100% recurrent success.

## 7. Failure traces

`results/failure_traces.json` stores the first 12 fixed-order OOD baseline
failures with raw observations, expected and predicted fields, all field logits,
recurrent activations, PC, instruction words, and execution events.

In OOD scenario `ood-0000` (`write` then `read`, partial write), the baseline
correctly emits the first three argument copies. At the fourth instruction it
should emit `ADDI a7,x0,64`; instead it emits `ADDI x0,x0,0`. It then repeats
no-ops until the 48-step limit and never invokes a syscall. This illustrates why
its nonzero field accuracy coexists with zero end-to-end success.

## 8. Compute and memory

All final training used MPS on the same M3 Pro/18 GB machine at git commit
`9f0657299457e3d0985efee8c95eff6d125f6e53`.

| Operation | Measured cost | Peak RSS |
|---|---:|---:|
| Direct programmed construction | 0.0317 s | 243 MiB |
| Full baseline training | 72.41 s mean | 461 MiB maximum |
| Full hybrid training | 72.27 s mean | 460 MiB maximum |
| 32-scenario training | 8.38/8.40 s baseline/hybrid | 384 MiB maximum |
| 128-scenario training | 20.60/20.01 s baseline/hybrid | 436 MiB maximum |
| Nine immediate-decoder runs | 51.68 s total | 358 MiB |

Recurrent single-step neural latency was approximately 278 µs baseline, 293 µs
hybrid, and 276 µs programmed. This measures the network, not Unicorn. The
deterministic controller took 341 µs
per complete OOD scenario including
emulation; those scopes are not directly comparable. No neural accuracy or
protocol advantage over the deterministic controller was observed.

## 9. Limitations

1. Direct programming still compiles a known protocol. Held-out pairs test
   recombination of explicitly constructed transition rules, not discovery.
2. The clamped event/recurrent architecture is designed for exact Boolean
   programming. Its saturation likely contributes to supervised optimization
   difficulty; one LR and one recurrent cell family were tested.
3. The deterministic controller is simpler and equally accurate. There is no
   measured deployment advantage for the neural version.
4. The syscall task set is small and fixed. Compound chains such as
   `EINTR → partial → success` and unexpected host-like faults are not covered.
5. Actual conditional branches and explicit LW/SW are evaluated in the separate
   instruction decoder study, not required inside recurrent syscall traces.
6. Structured immediate models are not parameter-matched exactly, and execution
   equivalence is weaker than exact-word correctness.
7. No natural-language task understanding was tested. Optional Qwen0.5B
   integration was skipped to preserve a complete core experiment.
8. MPS head-only latency is noisy, and peak RSS is process-level rather than a
   tensor-size estimate.

## 10. Explicit answers

### 1. Does weight programming still help without protocol-specific inputs?

**Yes for direct construction; not reliably for subsequent supervised learning.**
The raw recurrent programmed model is 100% successful, whereas supervised
baselines are 0%. This is a large construction advantage, but also exposes a
major optimization and architecture dependence.

### 2. Does it improve generalization to unseen machine states?

**The programmed model generalizes perfectly over the tested raw-state shifts.**
It handles unseen PCs, buffers, lengths, randomized registers/memory, and held-out
operation pairs. Learned models generalize poorly. This does not establish
generalization to new instructions or syscall semantics.

### 3. Does it reduce the training data needed for recurrent execution control?

**Direct programming reduces it to zero for a known controller. Hybrid training
does not show a useful low-data learning advantage.** At 32 and 128 scenarios,
every trained hybrid has 0% OOD task success. Experiment 1's sample-efficiency
result therefore did not survive this harder recurrent setting.

### 4. Can the model recover from unexpected execution outcomes?

**The programmed and deterministic models recover from all 49 injected OOD
recovery cases. Learned controllers largely cannot.** Hybrid mean OOD recovery
is 4.08%; baselines recover none. Claims are limited to the injected
EINTR/partial/error scripts, not arbitrary faults or compound outcome chains.

### 5. Does structured instruction decoding improve end-to-end success?

**Qualified yes in the instruction-execution ablation.** Bitwise structured
decoding achieves 50.13% OOD execution success versus 40.89% for categorical
immediate fields and 42.71% for hierarchical sign/magnitude. It also removes the
closed whole-word restriction. It remains far from reliable numerical control,
and the recurrent experiment lacks a nonstructured control for isolation.

### 6. Is there evidence that this approach could scale toward a general-purpose Reflex controller?

**Only weak component-level evidence.** Raw recurrent circuits and structured
field decoding are reusable ideas. The fixed protocol, engineered clamped cell,
failed supervised baselines, unstable hybrid, and deterministic parity argue
against claiming a scalable general controller. Structured decoding is more
immediately relevant to Reflex than wholesale weight-programmed control.

## Recommendation for Experiment 3

Test whether the optimization failure, rather than raw-state programming itself,
is the blocker. Use a standard GRU or a stable gated variant and compare:

1. random supervised training with a small, non-saturating initialization;
2. a **frozen programmed recurrent core plus a small trainable residual/output
   adapter**;
3. fully trainable programmed initialization at a separately validation-selected
   lower LR;
4. deterministic control.

Keep raw observations and structured bitwise fields. Add actual branch-based
recovery, explicit LW/SW, and compound `EINTR → partial → success` outcomes.
The smallest decisive test is whether a frozen programmed core can learn a
previously unseen recovery residual without degrading its 100% regression suite.
If it cannot, or if a standard GRU baseline quickly matches it, the claimed
weight-programming advantage should be narrowed further.
