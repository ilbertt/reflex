# Weight-space programming for RV32I syscall control

This is a self-contained, standalone experiment. It does not modify Reflex's
7B model, training commands, or checkpoints. It reuses `reflex.riscv` for
Unicorn emulation and RV32I encoding.

**Read [REPORT.md](REPORT.md) for the measured findings and limitations.** The
headline result is not that neural control beats a deterministic protocol
implementation—it does not. The useful result is that an explicit ReLU
controller can be constructed without gradients, supplies a strong low-data
initialization, and admits a localized repair in this modular benchmark.

## What is implemented

- **Track A:** sandboxed, in-memory `read`, `write`, `close`, and `exit` using
  Linux RISC-V syscall numbers. The controller emits argument moves, arithmetic
  for partial-write recovery, syscall-number setup, and `ecall` instructions.
  Injected success, `EINTR`, partial-write, and terminal-error outcomes are
  deterministic. No host filesystem or network access is used.
- **Three comparable conditions:** random supervised baseline, directly
  weight-programmed controller, and programmed-initialization hybrid. Each has
  7,597 parameters and the same 65 → 96 ReLU → 13 architecture.
- **Repair:** a baseline trained without partial-write traces, captured failure
  activations/logits, a direct 12-unit circuit graft, a support- and
  L2-matched random patch, and development-only fine-tuning.
- **Track B:** ADDI, ADD, SUB, LUI, LW, SW, BEQ, and BNE composition with
  whole-word codebook versus field/bit-structured decoding. Reference words
  are executed in Unicorn, including negative immediates and branch offsets.
- Fixed train/validation/test/OOD splits, three seeds, negative and deterministic
  controls, closed-loop execution evaluation, runtime/RSS/latency measurements,
  checkpoints, JSON metrics, and plots.

The direct programmed model is a real `nn.Module`: 67 hidden conjunction units
are assigned tensor values directly and output matrices route their activations
to actions. Neural rollout never calls `reference_actions` or the programming
rules. There is no optimizer, backpropagation, or gradient-derived update in
`program.py`, `construct_programmed`, or `direct_patch`.

## Reproduce everything

Tested locally on an Apple M3 Pro, 18 GB unified memory, macOS 26.6.2, Python
3.12, PyTorch 2.4.1 MPS, and Unicorn 2.1.4. No model download is needed.

```bash
# From the repository root; installs into an isolated experiment .venv.
bash experiments/weight_space/reproduce.sh
```

The script takes a few minutes on the tested laptop and writes into this
directory. The repository root currently pins a CUDA-specific PyTorch index;
the isolated environment intentionally installs the macOS PyTorch wheel without
changing the root project dependencies.

### Individual commands

```bash
cd /path/to/reflex
EXP=experiments/weight_space
uv venv "$EXP/.venv" --python 3.12
uv pip install --python "$EXP/.venv/bin/python" -r "$EXP/requirements.txt"
export PYTHONPATH="$PWD/$EXP:$PWD"
PY="$EXP/.venv/bin/python"

# Tests and deterministically generated, execution-verified traces
$PY -m pytest "$EXP/tests" -q
$PY -c 'from weight_space.dataset import generate_dataset; generate_dataset("experiments/weight_space/results/data")'

# Direct construction (no training), negative/deterministic controls
$PY -m weight_space.program
$PY -m weight_space.controls

# One baseline; change --condition to hybrid and repeat with --seed 1,2
$PY -m weight_space.train --condition baseline --seed 0 --epochs 30 \
  --out "$EXP/checkpoints/baseline_seed0.pt" \
  --history "$EXP/results/history_baseline_seed0.json"
$PY -m weight_space.evaluate --checkpoint "$EXP/checkpoints/baseline_seed0.pt" \
  --out "$EXP/results/baseline_seed0.json"

# Low-data comparison: add --train-limit 16 or 64 to both conditions
# Repair original, direct/random patches, and fine-tuning comparison
$PY -m weight_space.train --condition baseline --seed 0 --epochs 30 --exclude-partial \
  --out "$EXP/checkpoints/repair_original.pt" \
  --history "$EXP/results/history_repair_original.json"
$PY -m weight_space.repair

# Secondary instruction-composition track
$PY -m weight_space.track_b --epochs 100 --seeds 0 1 2

# Aggregate metrics and reproduce all four plots
$PY -m weight_space.summarize
```

Use `--device cpu` on training/evaluation modules to disable MPS. All final
reported training runs used MPS. Runtime measurements include data setup where
indicated; peak RSS is measured with `resource.getrusage`, not estimated from
tensor sizes.

## Outputs

- `results/metrics.json`: aggregate metrics, configurations, git commit,
  hardware, all seeds, learning histories, and repair/Track B results.
- `results/{learning_curves,data_efficiency,repair,track_b}.png`: report plots.
- `results/data/manifest.json`: split sizes and dataset SHA-256 hashes.
- `results/repair/failures.json`: development failures with states' logits,
  hidden activations, predicted/expected actions, and execution events.
- `checkpoints/programmed.pt`, `baseline_seed{0,1,2}.pt`, and
  `hybrid_seed{0,1,2}.pt`: primary conditions.
- `checkpoints/repair_{original,patched,random_patch,finetuned}.pt`: repair.
- `checkpoints/track_b_*.pt`: secondary models.

Checkpoints are portable PyTorch state dictionaries. They are intentionally
covered by the repository's `*.pt` ignore rule and are not committed. Generated
NPZ datasets are likewise local artifacts; JSON metrics and plots are small
reproducible deliverables.

## Scope

This benchmark tests machine-state and argument generalization over a known
protocol, not discovery of new syscalls or arbitrary programs. PC-slot and
status features make the protocol deliberately programmable and learnable.
No Qwen checkpoint is downloaded or used; the optional language integration was
left out to keep the completed standalone comparisons bounded. A future prompt
embedding can be concatenated to the existing state features, but a static
embedding cannot represent evolving CPU state without this state-conditioned
controller.
