# Experiment 5: Cross-Representation Distillation

This experiment tests whether frozen code-language-model representations improve a
controller that emits **structured executable actions, not text**. It reuses
Experiment 4's deterministic VM, register-attention decoder, verified algorithm
families, structured losses, and RV32I differential backend without modifying the
original Reflex implementation.

See [REPORT.md](REPORT.md) for measured findings and
[results/metrics.json](results/metrics.json) for machine-readable configurations
and results. Raw per-seed outcomes, learning histories, failure traces, and plots
are under `results/`; local checkpoints are under `checkpoints/`.

## Architecture

```text
Natural-language task + ABI
        │ (once, offline/cacheable)
        ▼
Frozen Qwen2.5-Coder-0.5B-Instruct
        │ hidden states; zero trainable backbone parameters
        ▼
static pooled vector ───────────────┐
token states → cross-attention ─────┤
token states → 8 latent plan vectors┤
                                    ▼
Live registers + memory + PC → NCM state cross-attention → GRU
                                    │
                                    ▼
                 operation / register-attention / immediate heads
                                    │
                                    ▼
                    deterministic action execution in NCM VM
                                    └────── updated live state ──────┘
```

A–E all use the same Experiment 4 NCM state encoder, register-attention action
heads, structured validity masks, and deterministic execution semantics. The
recurrent controller is trained normally; it is not a weight-programmed GRU.
No A–E inference path tokenizes a program, generates source/assembly, parses JSON,
or invokes the text baseline. Cached task encoding requires zero backbone passes
per execution step. Cold task encoding is one backbone pass per task.

| Model | Conditioning | Trainable inference parameters (hidden 96) |
|---|---|---:|
| A `scratch` | Experiment 4 structured component/ABI task encoder only | 230,658 |
| B `static` | Mean-pooled frozen token states added to task context | 335,394 |
| C `token` | Per-step cross-attention to frozen token states | 354,210 |
| D `latent` | Eight learned task/state-derived persistent planning vectors | 438,882 |
| E `latent_distill` | D plus contrastive program-plan supervision during training | 438,882 at inference; 568,866 including training-only encoder |

The exact measured parameter counts and timings are recorded for every run.
Controls replace B's vectors with fixed random vectors, shuffle B's task/vector
assignment, or shuffle C's token-state assignment. Shuffles are deterministic and
fixed throughout training and evaluation. The structured ABI/component encoder
is retained in every condition, making A a strong scratch control: Qwen is not
the controller's only way to learn algorithm labels.

E's privileged `ProgramPlanEncoder` reads the verified static reference program
**only during training**. Paired student/teacher InfoNCE, cosine matching, and a
variance penalty supervise the task-only planner. The teacher modules can be
removed before inference (covered by a unit test). E is therefore task-only at
execution; no program-conditioned rollout is presented as a fair baseline.

## Verified data and separation

The twelve Experiment 4 primitive families and six seen compositions are reused.
Nine pair/triple compositions remain entirely held out. Every deterministic
reference is executed and compared with independent Python semantics, including
all 64 final memory words and every named output register. Complete initial,
intermediate, action, and final states plus provenance/verification metadata are
stored in `results/data/teacher_trajectories.json.gz` (generated, not committed).

| Split | Scenarios | Purpose |
|---|---:|---|
| Train | 1,024 | Multiple randomized examples per primitive/seen composition |
| Validation | 128 | Model/learning-curve monitoring |
| Test | 192 | Unseen exact inputs, states, and traces |
| OOD | 384 | 64 each: register ABI parity, values, longer loops, memory layouts, held-out compositions, unseen paraphrases |

Training uses a short-to-long curriculum: epochs 0–4 cap reference trajectories
at 24 steps, epochs 5–9 at 48, and later epochs include all trajectories. Every
condition sees the same examples, order, 35-epoch budget, optimizer, and seeds
0/1/2. A 256-scenario sample-efficiency condition is run for A/B/D.

Prompts contain the task, stage ABI, and constant parameters, never the reference
program or next action. Actual values come from permitted initial/live machine
state. Exact trace and held-out-composition assertions are inherited from the
Experiment 4 generator. The paraphrase templates are used only by their OOD
cohort. The dataset manifest records hashes and leakage audits.

## Frozen representations

The backbone is `Qwen/Qwen2.5-Coder-0.5B-Instruct` at revision
`ea3f2471cf1b1f0db85067f1ef93848e38e88c25` (about 1 GB downloaded). Final-layer
hidden states are cached as variable-length float16 tensors, with float32
conversion only in the controller. Mean pooling respects the attention mask.
Prompts are checked for truncation. Cache manifests record the model revision,
per-split wall time, logical backbone passes, token counts, and process RSS.

## Text-to-code control

Model F uses the same frozen Qwen to generate a documented custom NCM assembly
language. A strict assembler resolves labels into ordinary NCM `Action` objects;
the same VM and full-state verifier determine success. Generation is greedy with
a 384-new-token cap on a stratified 90-task cohort (36 test tasks and nine tasks
from each of six OOD groups). Raw outputs, compile errors, token counts, wall
time, and prefill/cached-token passes are retained. Text generation is never part
of A–E execution.

## Reproduce

Tested locally on the specified Apple Silicon host. This isolated environment
avoids the repository root's CUDA-specific PyTorch index. `tmux` is recommended
for monitoring long jobs.

```bash
cd /path/to/reflex
git switch experiment/cross-representation-distillation
bash experiments/cross_representation_distillation/reproduce.sh
```

To run individual phases:

```bash
export ROOT="$PWD"
export EXP="$ROOT/experiments/cross_representation_distillation"
export PYTHONPATH="$EXP:$ROOT/experiments/neural_compute_machine:$ROOT"
export PY="$EXP/.venv/bin/python"

uv venv "$EXP/.venv" --python 3.12
uv pip install --python "$PY" -r "$EXP/requirements.txt"
$PY -m pytest experiments/neural_compute_machine/tests "$EXP/tests" -q

# Verified tasks and frozen activations (downloads only the 0.5B model).
$PY -m crd.tasks
$PY -m crd.backbone --benchmark-only
$PY -m crd.backbone --device mps --batch 8

# Primary A–E, three seeds, then essential controls and low-data comparison.
bash "$EXP/run_grid.sh" primary
bash "$EXP/run_grid.sh" controls
bash "$EXP/run_grid.sh" lowdata

# Same-backbone text-to-assembly baseline.
$PY -m crd.text_baseline

# Latent probes/collapse and causal plan zero/reversal ablations.
$PY -m crd.diagnostics --checkpoint "$EXP/checkpoints/latent_seed0.pt" \
  --out "$EXP/results/latent_seed0.diagnostics.json"
$PY -m crd.diagnostics --checkpoint "$EXP/checkpoints/latent_distill_seed0.pt" \
  --out "$EXP/results/latent_distill_seed0.diagnostics.json"

# Device, exact RV32I lowering, tables, paired comparisons, and plots.
$PY -m crd.benchmark
$PY -m crd.summarize --root "$EXP"
```

One training/evaluation run can also be invoked directly:

```bash
$PY -m crd.train --condition token --seed 0 --epochs 35 --device cpu \
  --out "$EXP/checkpoints/token_seed0.pt"
$PY -m crd.execution --checkpoint "$EXP/checkpoints/token_seed0.pt" \
  --device cpu --details --out "$EXP/results/token_seed0.json"
```

`run_grid.sh` skips completed result files. Delete a specific result to rerun it;
use `SEEDS="0"` or `EPOCHS=35` environment overrides when needed. Do not delete
shared caches while jobs are running.

## Outputs and storage limits

- `results/metrics.json`: seeds, hashes, git/environment information, aggregate
  and per-run measurements, paired comparisons, and text-cohort efficiency.
- `results/summary.md` and `results/plots/*.png`: generated measured tables/plots.
- `results/*_seed*.json`: raw teacher-forced and closed-loop per-scenario outcomes.
- `results/*.failures.json`: bounded, family-diverse complete failure traces.
- `results/*diagnostics.json`: latent family/parameter probes, similarity,
  effective rank, and plan ablations.
- `checkpoints/`: saved local model weights and learning histories. These and the
  roughly 415 MB activation cache are intentionally not committed.

Peak process memory is measured using `resource.getrusage`, not inferred from
parameter counts. Controller experiments default to CPU because small recurrent
workloads can be slower on MPS; backbone extraction and generation are separately
benchmarked rather than assumed to have the same optimum.

## Scope and sources

Experiment 4's reports and source were restored from its local branch for direct
reuse. Experiments 1–3 motivate the structured decoder and the distinction between
programmed existence proofs and extensible learning. The supplied arXiv URL
`2609.12303` is *Breaking the Token Ceiling: Distilling Smaller, Stronger Byte
Models*, not weight-space programming. The supplied weight-space blog and toy
report were inspected; their relevant lessons here are independent verification,
evaluation-leakage audits, and not confusing a hand-compiled program with learned
algorithmic control.
