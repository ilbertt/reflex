# Reflex v6

Reflex now runs bounded computations in actual unprivileged CPU workers. A model installs a numerical policy that selects which pending job is eligible, how jobs rank, when the queue wakes, and whether a failed job may retry. The pool preserves queued inputs and completed results across policy replacement. Both real hosts also ran a generated scoring graph as compiled machine code. [Report](REPORT.md) · [Measurements](results/metrics.json) · [Progress and costs](PROGRESS.md)

## Run the result

Use Python 3.12 on macOS ARM64 or Linux x86-64, a C compiler, Git, curl and tmux. The C program being compiled is the fixed, tracked worker interpreter. Model outputs are numerical data. The Linux worker requires its unprivileged isolation mechanisms, and the Mac worker uses the pure-computation sandbox profile. Reproduction stops if required protection or telemetry is unavailable.

```bash
git clone --branch experiment/native-modality-v6 --single-branch https://github.com/ilbertt/reflex
cd reflex
git config core.hooksPath .githooks
python3.12 -m venv .venv
.venv/bin/pip install 'torch>=2.8' numpy safetensors==0.8.0 unicorn==2.1.4 pytest==9.2.0 wasmtime==51.0.0
tmux new-session -s reflex-v6-replay -e "REFLEX_V6_PYTHON=$PWD/.venv/bin/python" 'bash experiments/native_modality_v6/reproduce.sh'
```

The launcher restores v5 and v6 from GitHub, checks every destination file, regenerates CPU predictions from the exported adapters, recomputes the original scheduling and binding outcomes, and verifies all recorded worker outputs. It runs a new single-worker OS proof, fresh native CPU execution and a real two-worker policy change. Duration, measured bytes resident and live timing depend on the machine. The audit of the published trials uses their original OS observations.

## Live demonstrations

After hydration, run this command to reproduce the **canonical** image/interactive preference change using the validation-selected model. Removing `--canonical` tests the literal A request; the studied model returned valid bytes but did not satisfy the full literal policy. The command displays semantic and output checks separately.

```bash
tmux new-session -s reflex-v6-change '.venv/bin/python -m experiments.native_modality_v6.demo --adapter experiments/native_modality_v6/.runs/evidence/scheduler/typed-42 --v5 experiments/native_modality_v5/.runs/evidence --scenario change --canonical --out /tmp/reflex-v6-change.json'
```

The following command regenerates the separately reported **held-out to held-out** preference transition. Seed 137 of the joint native arm was the one independently worded success among twelve fixed fits. This is an example selected after scoring. It starts real jobs, samples worker CPU above the 12 ms boundary, replaces the policy on the same live queue, injects a bounded output failure, and independently checks the outputs and the old-policy counterfactual. Use a fresh output path for each invocation.

```bash
tmux new-session -s reflex-v6-held '.venv/bin/python -m experiments.native_modality_v6.demo --adapter experiments/native_modality_v6/.runs/evidence/scheduler/joint-137 --v5 experiments/native_modality_v5/.runs/evidence --scenario held --out /tmp/reflex-v6-held.json'
```

To repeat compiled host execution, use `python -m experiments.native_modality_v6.native_demo --scheduler DATA/scheduler --out /tmp/native.json`, with `DATA` replaced by the restored v6 evidence directory. `native_pool` takes the same scheduler argument plus `--v5-evidence` and `--out /tmp/native-pool.json.gz`; it makes the native scorer the actual decision source for the pool. The ordinary pool benchmark uses the numerical Python interpreter for scoring. Both use the same unprivileged C byte-buffer workers.

## Evidence and retraining

The v6 release restores 217 files, including 34 inference exports, verified annotated corpora, event catalogs, emitted policies, full execution and failure records, raw timing/telemetry, cold-restoration results and native compilation receipts. The pack's SHA-256 is `f316a7cd28d77914f13838392f2c4526b8b928efea6a76e6e859d8d2eed389b2`. The v5 release supplies the original frozen weights, generated subgraphs and the learned image-processing object. [V6 evidence release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v6-evidence) · [Per-file manifest](results/artifact-manifest.json) · [V5 prerequisite](https://github.com/ilbertt/reflex/releases/tag/native-modality-v5-evidence)

For fresh GPU training, verify stock, price and available budget, provision one pod using the [measured configuration](infra/pod.json), and run `bash experiments/native_modality_v6/infra/retrain.sh` in tmux from a clean checkout. It writes simulation evidence, trained adapters and actual Linux measurements under a new `REFLEX_V6_OUT` directory. The private owner backup lives at `~/Reflex-Archives/native-modality-v6/`; `gpu-files.sha256` records all original pod-side hashes. A preliminary Mac harness run with mismatched protocol revisions is retained privately and excluded from measured results.

[Worker protection and accounting](WORKER.md) · [Event binding](binding/README.md) · [Real-pool protocol](POOL_PROTOCOL.md) · [Learning design](SCHEDULER_STUDY.md) · [Continuous crossover](POOL_CROSSOVER.md) · [System audit and migration roadmap](ROADMAP.md)
