# Experiment 3: preserve programmed control while learning

Experiment 3 instruments the Experiment 2 hybrid collapse and tests frozen-base
residual learning on capabilities the base cannot emit: LW/SW copies and
branch/JAL-based compound write recovery. Original and new capability metrics
are separate. Acquisition excludes early-terminal traces that never reach a new
operation.

See [REPORT.md](REPORT.md) for the actual outcome and critical-criterion audit.

## Reproduce

Use the existing local environment and run from the repository root:

```bash
bash experiments/weight_space/experiment_3/reproduce.sh
```

Individual stages:

```bash
EXP3=experiments/weight_space/experiment_3
PY=experiments/weight_space/.venv/bin/python
export PYTHONPATH="$PWD/$EXP3:$PWD/experiments/weight_space/experiment_2:$PWD"

$PY -m pytest "$EXP3/tests" -q
$PY -m wsp3.diagnostics --epochs 10
$PY -c 'from wsp3.extended import generate; generate("experiments/weight_space/experiment_3/results/data")'
$PY -m wsp3.controls

# Zero-initialized additive residual; change mode/objective/seed for other runs.
$PY -m wsp3.train --mode residual --objective ce --seed 0 --epochs 50 \
  --out "$EXP3/checkpoints/residual_ce_n512_seed0.pt"
$PY -m wsp3.evaluate --checkpoint "$EXP3/checkpoints/residual_ce_n512_seed0.pt" \
  --out "$EXP3/results/residual_ce_n512_seed0.json"

# Other objectives: --objective dagger or combined; low data: --new-limit 64/256.
$PY -m wsp3.failures
$PY -m wsp3.summarize
```

Phase 1 diagnostics and early runs used PyTorch MPS. After observed system
memory pressure, the remaining grid and all final inference comparisons used CPU;
device metadata and timings are separated in the report. Checkpoints and generated
NPZ datasets stay local under the repository ignore rules. Previous experiment files are imported
read-only and never overwritten.
