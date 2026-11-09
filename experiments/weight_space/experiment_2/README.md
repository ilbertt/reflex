# Experiment 2: raw-state recurrent execution control

Experiment 2 removes Experiment 1's PC-slot, operation-status, and protocol-phase
features. A 33,984-parameter clamped recurrent controller observes raw registers,
relocated PC, memory bytes, signed syscall result, execution flags, and two goal
tokens. It emits structured RV32I fields, executes in Unicorn, and carries its
hidden state to the next cycle.

See [REPORT.md](REPORT.md) for measured results. Experiment 1 files and
checkpoints are preserved unchanged.

## Reproduce

From the repository root, using the Experiment 1 isolated environment:

```bash
bash experiments/weight_space/experiment_2/reproduce.sh
```

Or run individual stages:

```bash
EXP2=experiments/weight_space/experiment_2
PY=experiments/weight_space/.venv/bin/python
export PYTHONPATH="$PWD/$EXP2:$PWD/experiments/weight_space:$PWD"

$PY -m pytest "$EXP2/tests" -q
$PY -c 'from wsp2.data import generate; generate("experiments/weight_space/experiment_2/results/data")'
$PY -m wsp2.program

# One full supervised run; use --condition hybrid and --seed 1,2 as needed.
$PY -m wsp2.train --condition baseline --seed 0 --epochs 100 \
  --out "$EXP2/checkpoints/baseline_seed0.pt" \
  --history "$EXP2/results/history_baseline_seed0.json" \
  --metrics "$EXP2/results/train_baseline_seed0.json"
$PY -m wsp2.evaluate --checkpoint "$EXP2/checkpoints/baseline_seed0.pt" \
  --out "$EXP2/results/baseline_seed0.json"

# Low-data runs use --train-limit 32 or 128 for both conditions.
# Immediate decoding uses no whole-word codebook.
$PY -m wsp2.immediate --epochs 100 --seeds 0 1 2
$PY -m wsp2.failures
$PY -m wsp2.summarize
```

All final reported training used PyTorch MPS. Add `--device cpu` to individual
training/evaluation commands for CPU execution. The script writes portable
PyTorch checkpoints locally; the repository's `*.pt` rule prevents committing
them. Data NPZ files are deterministic generated artifacts.

## Implementation map

- `wsp2/machine.py`: relocated raw RV32I CPU and virtual syscall services
- `wsp2/observations.py`: shared raw 60-value observation vector
- `wsp2/fields.py`: structured instruction fields and deterministic labels
- `wsp2/model.py`: recurrent cell, field decoder, and direct weight circuits
- `wsp2/data.py`: fixed splits and independently executed reference traces
- `wsp2/train.py`: recurrent backpropagation through supervised sequences
- `wsp2/evaluate.py`: closed-loop execution, recovery, length, and latency
- `wsp2/immediate.py`: bitwise/hierarchical/categorical immediate comparison
- `wsp2/failures.py`: instruction-level held-out failure capture

No natural-language model is used. Qwen integration was optional and was not
allowed to displace the completed raw-state experiments.
