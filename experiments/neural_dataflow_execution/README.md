# Experiment 6B: Neural Dataflow Execution

This standalone experiment tests whether persistent, automatically allocated
computational values improve closed-loop control relative to Experiment 4/5's
register-attention NCM. It also compares autoregressive and bounded multi-action
structured decoders inspired by LeRobot VLA policies. No text, source, assembly,
or JSON is generated in the neural execution loop.

Read [REPORT.md](REPORT.md) for the assessment and negative results. All reported
tables are generated from recorded JSON by `nde.summarize`.

## Architecture

```text
structured task/ABI + exact live dataflow state
                  │
                  ▼
 value/content/dependency encoder + memory/PC encoder + GRU action expert
                  │
                  ▼
 operation + source pointers + exact constant digits + branch/return fields
                  │                         ▲
                  ▼                         │
       deterministic SSA dataflow VM ───────┘
                  │
                  ▼ deterministic lowering
                RV32I / Unicorn
```

- Sixteen explicit initial inputs and every value-producing action receive
  runtime-owned immutable identities. There is no destination-register head.
- Exact signed/unsigned 32-bit operations use the same semantics as NCM. Memory
  is a 256-byte little-endian sandbox with aligned word LOAD/STORE.
- Pruned SSA conversion inserts PHI nodes for loop-carried values. RETURN records
  each task output; HALT terminates. Execution is bounded to 256 actions.
- Pointer attention is observation-permutation equivariant. The categorical
  control instead classifies fixed value handles. Both masks restrict sources
  to existing values.
- Constants use exact three-nibble composition by default. Parallel legacy bits
  and an autoregressive bitwise decoder are measured ablations.
- Chunks contain discrete structured actions. In-chunk produced values are
  placeholders with unknown contents; exact execution validates every committed
  action. BRANCH, STORE, and HALT force chunk boundaries.
- RV32I lowering uses conservative memory-backed SSA allocation, explicit spill
  slots, parallel PHI edge copies, and separate task/result memory regions.

## Data separation

The original Experiment 5 train/validation/test/OOD scenarios are preserved.
Twelve primitive families and six seen compositions are trained; nine complete
pair/triple compositions remain held out. OOD covers register ABI parity,
full-width values, longer loops, memory layouts, compositions, and paraphrases.
A separate 64-scenario `critical` split tests filter → signed accumulation →
memory store. Its complete program template never occurs in training. Every
reference is checked against independent task semantics and full final memory.
Exact trace collisions with training are rejected. Value-observation
permutations are applied only as a robustness intervention.

Dataflow traces include explicit PHI and RETURN actions and therefore are not
step-for-step identical to register traces. This non-equivalence is disclosed in
the report rather than hidden in an action-accuracy comparison.

## Reproduce

Tested on Apple M3 Pro / 18 GB, Python 3.12, PyTorch 2.4.1, with no CUDA or
foundation-model download. The Experiment 5 environment already contains the
required CPU dependencies. To create a clean environment instead:

```bash
uv venv experiments/neural_dataflow_execution/.venv --python 3.12
uv pip install --python experiments/neural_dataflow_execution/.venv/bin/python \
  -r experiments/neural_dataflow_execution/requirements.txt
```

Set paths (change `PY` to the new environment if created above):

```bash
export ROOT="$PWD"
export EXP="$ROOT/experiments/neural_dataflow_execution"
export PY="$ROOT/experiments/cross_representation_distillation/.venv/bin/python"
export PYTHONPATH="$EXP:$ROOT/experiments/cross_representation_distillation:$ROOT/experiments/neural_compute_machine:$ROOT"
```

Run phases in order:

```bash
# 0. Controlled oracle diagnosis; cached Qwen is used only by token checkpoints.
$PY -m nde.oracle --checkpoints \
  experiments/cross_representation_distillation/checkpoints/scratch_seed0.pt \
  experiments/cross_representation_distillation/checkpoints/scratch_seed1.pt \
  experiments/cross_representation_distillation/checkpoints/scratch_seed2.pt \
  experiments/cross_representation_distillation/checkpoints/token_seed0.pt \
  experiments/cross_representation_distillation/checkpoints/token_seed1.pt \
  experiments/cross_representation_distillation/checkpoints/token_seed2.pt \
  --out "$EXP/results/oracle_interventions.json"

# 1. Compile and independently verify all deterministic dataflow references.
$PY -m nde.tasks
$PY -m pytest "$EXP/tests" -q

# 2–3. Train and evaluate the main controllers (repeat seeds 1 and 2).
$PY -m nde.train --kind df_pointer --seed 0 --epochs 35 \
  --out "$EXP/checkpoints/df_pointer_seed0.pt"
$PY -m nde.evaluate --checkpoint "$EXP/checkpoints/df_pointer_seed0.pt" \
  --details --out "$EXP/results/df_pointer_seed0.json"
$PY -m nde.train --kind df_categorical --seed 0 --epochs 35 \
  --out "$EXP/checkpoints/df_categorical_seed0.pt"
$PY -m nde.evaluate --checkpoint "$EXP/checkpoints/df_categorical_seed0.pt" \
  --details --out "$EXP/results/df_categorical_seed0.json"

# Ablations and sample efficiency.
$PY -m nde.train --kind df_pointer --seed 0 --no-provenance \
  --out "$EXP/checkpoints/df_pointer_no_provenance_seed0.pt"
$PY -m nde.train --kind df_pointer --seed 0 --immediate legacy \
  --out "$EXP/checkpoints/df_pointer_legacy_seed0.pt"
$PY -m nde.train --kind df_pointer --seed 0 --immediate bitwise \
  --out "$EXP/checkpoints/df_pointer_bitwise_seed0.pt"
$PY -m nde.train --kind df_pointer --seed 0 --no-persistent \
  --out "$EXP/checkpoints/df_pointer_feedforward_seed0.pt"
$PY -m nde.train --kind df_pointer --seed 0 --train-limit 256 \
  --out "$EXP/checkpoints/df_pointer_n256_seed0.pt"

# 4. VLA-inspired chunk objective and open-loop/receding-horizon execution.
$PY -m nde.train --kind df_pointer --seed 0 --decoder chunk --chunk-size 8 \
  --out "$EXP/checkpoints/df_pointer_chunk_seed0.pt"
$PY -m nde.chunks --checkpoint "$EXP/checkpoints/df_pointer_chunk_seed0.pt" \
  --split test --out "$EXP/results/chunk_test.json"
$PY -m nde.chunks --checkpoint "$EXP/checkpoints/df_pointer_chunk_seed0.pt" \
  --split critical --out "$EXP/results/chunk_critical.json"

# 5–7. Exact lowering, device selection, deterministic control, tables and plots.
$PY -m nde.lower
$PY -m nde.benchmark
$PY -m nde.evaluate --deterministic --out "$EXP/results/deterministic.json"
$PY -m nde.summarize --root "$EXP"
```

Use `tmux` for long training jobs. Individual evaluation supports `--splits` and
`--limit`; training supports `--train-limit`, `--device`, and `--seed`.

## Artifact map

- `results/oracle_interventions.json`: all ten reference-state and closed-loop
  interventions, oracle coverage, confusion matrices, horizon sensitivity.
- `results/failure_traces.json`: compact actual failure traces; full local
  `results/df_*.json` and oracle traces contain unabridged rollouts with selected
  handles/dependencies (large generated artifacts are intentionally not committed).
- `checkpoints/*.pt`, `*.train.json`, `*.history.json`: local weights, learning
  curves, measured training time and peak RSS. Checkpoints are not committed.
- `results/chunk_*.json`: chunk validity, early exits, commit prefixes, latency,
  replanning and execution outcomes.
- `results/handle_relabeling.json`: closed-loop random bijections of actual VM
  value identities, separate from observation-order permutation tests.
- `results/rv32_differential.json`: randomized differential lowering results.
- `results/metrics.json`, `summary.md`, `plots/`: generated measured aggregate.
- `tests/`: VM, provenance, loops, memory, validation, constants, pointer
  equivariance, chunk semantics, and RV32I lowering tests.

## VLA references and scope

The inspected references are LeRobot's VLA architecture figure, LingBot-VLA 2.0,
and VLA-JEPA documentation. The borrowed ideas are task context, state encoding,
an action expert, action chunks, and replanning. Robot-specific continuous flow
matching is not applied to categorical opcodes or pointers. Discrete denoising
was optional and is not implied by the structured chunk implementation.

This is a small templated algorithm-control benchmark with explicit component
and ABI tokens, not open-ended programming or evidence of foundation-model
algorithmic understanding. The original Reflex architecture and Experiments 1–5
are not modified.

## Replay the preserved study

Run `bash experiments/neural_dataflow_execution/reproduce.sh --replay` from the repository root in tmux, with `PY` set to an interpreter containing the study dependencies. This verifies the research archive, runs the test suite, and checks that the reconstructed metrics and oracle summary are byte-identical to the checked-out commit. The normal invocation runs the training workflow; set `SEEDS="0 1 2"` to specify its seed list. [Archive recovery](../../research-archive/README.md)
