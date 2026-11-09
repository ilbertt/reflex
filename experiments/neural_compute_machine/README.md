# Experiment 4: Neural Compute Machine

This standalone experiment tests whether a small neural controller can learn
algorithms by emitting structured actions into a deterministic virtual machine.
It does not modify the original Reflex model or Experiments 1–3. No foundation
model checkpoint or text generation is used.

Read [REPORT.md](REPORT.md) for measured results, including negative results and
comparison limitations. Raw JSON measurements are in `results/`.

## Architecture

- **VM:** 16 mutable uint32 virtual value slots, 64 aligned uint32 memory words
  at `0x5000`, an execution position, bounded 256-action execution, and HALT.
- **ISA:** CONST, ADD, SUB, AND, OR, XOR, SHL, SHR, EQ, LT, LOAD, STORE,
  BRANCH-if-nonzero, HALT. Arithmetic wraps to 32 bits; LT is signed; SHR is
  logical; shift counts use five bits. There are no algorithm-specific actions.
- **Controller:** 34-value bit/numeric encoding per live state token, cross
  attention over state, a GRU recurrent state, and masked operation/register/
  immediate heads. Controllers contain about 0.2M parameters.
- **Comparison:** NCM with value-sensitive register attention; NCM with
  categorical register heads; structured RV32I with categorical physical
  register heads. Trunks, tasks, traces, loss masking, optimizer, and budgets are
  shared. NCM-categorical vs RV32I isolates the action space more cleanly than
  the attention-vs-RV32I comparison.
- **Execution correctness:** final task state and memory are authoritative.
  Alternative action sequences are accepted; matching a reference trace is not
  required for closed-loop success.

The model receives component tokens, argument/output slot ABI mappings, live
registers/memory, current execution position, and execution feedback. It does
not receive a reference program, next action, reference PC map, phase label, or
intermediate correctness score. Current execution position is ordinary machine
state, not a reference-program instruction.

## Data and OOD

Twelve primitive families cover multi-step arithmetic/bitwise operations,
constant construction, conditional arithmetic, accumulation/counters, repeated
addition, popcount, shift-and-add multiplication, array summation, copying,
conditional counting, and search. Verified pair compositions are also trained.
Nine pair/triple compositions are completely held out for OOD evaluation.

The deterministic generator executes every reference program and compares it to
independent Python task semantics. Train/validation/test/OOD scenario seeds and
exact execution traces are disjoint. OOD has five measured groups: unseen
slot-combination parity, full-width/unfamiliar operands, longer loops/arrays,
unseen memory offsets, and held-out algorithm compositions.

## Reproduce

Tested on the specified Apple M3 Pro / 18 GB host. The isolated environment
avoids the repository root's CUDA-specific PyTorch index.

```bash
cd /path/to/reflex
bash experiments/neural_compute_machine/reproduce.sh
```

Individual commands:

```bash
export EXP=experiments/neural_compute_machine
export PYTHONPATH="$PWD/$EXP:$PWD"
export PY="$EXP/.venv/bin/python"

$PY -m pytest "$EXP/tests" -q
$PY -m ncm.programs --out "$EXP/results/data"
$PY -m ncm.rv32
$PY -m ncm.benchmark

$PY -m ncm.train --kind ncm_attention --seed 0 --epochs 50 --device cpu \
  --out "$EXP/checkpoints/ncm_attention_n1024_seed0.pt"
$PY -m ncm.evaluate \
  --checkpoint "$EXP/checkpoints/ncm_attention_n1024_seed0.pt" \
  --out "$EXP/results/ncm_attention_n1024_seed0.json" --device cpu

# Bounded execution-guided search and, only if it recovers new tasks, distillation.
$PY -m ncm.search --checkpoint "$EXP/checkpoints/ncm_attention_n1024_seed0.pt" \
  --out "$EXP/results/search_attention_registers_seed0.json" --split ood --group registers --limit 32
$PY -m ncm.distill --checkpoint "$EXP/checkpoints/ncm_attention_n1024_seed0.pt" \
  --searched "$EXP/results/search_attention_registers_seed0.distill.json" \
  --out "$EXP/checkpoints/ncm_attention_distilled_seed0.pt"
```

CPU is the default because the measured small-recurrent-workload benchmark is
much faster than MPS on PyTorch 2.4.1. All random seeds and dataset hashes are
recorded. Peak memory is measured process RSS (`resource.getrusage`), not an
estimate from parameter count.

## Scope and sources

This is a controlled algorithm-learning benchmark, not language-conditioned
general programming. Virtual slots remove RV32I's hardwired x0 and enlarge the
effective immediate/branch convenience in some places; they do not implement
arithmetic in neural weights. Explicit destination slots are retained in this
phase; automatic destination allocation is not claimed as a tested improvement.
The main RV32I mapping is virtual `v{i}` to physical `x{i+1}`, while randomized
nonzero physical allocations are tested separately by the backend.

The supplied arXiv URL `2609.12303` is **Breaking the Token Ceiling: Distilling
Smaller, Stronger Byte Models**, not a weight-space-programming paper. It was
inspected and is not cited as evidence for this architecture. The weight-space
blog and toy-example report motivate avoiding disguised hand compilation and
reporting exact evaluation boundaries; Experiment 4 therefore uses randomly
initialized gradient-trained controllers rather than programmed state machines.
