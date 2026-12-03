# Reflex v5

A trained controller can install a numerical event handler that decides when to enqueue a job, what to compute, and when resource conditions permit it to run. The same volume can survive a new preference with outstanding jobs. The broadest learned models still struggled to choose which event should wake a correct handler. [Study report](REPORT.md) · [Measurements](results/metrics.json) · [Progress and costs](PROGRESS.md)

## Reproduce from GitHub

Use Python 3.12, Git, curl and tmux. A clean checkout downloads both public evidence packs and verifies each file before use. The scripts rebuild the split audits, re-execute the recorded numerical or assembly actions, exercise independent event workers and regenerate neural predictions from the exported weights. This CPU replay uses the event simulator and the inherited v3 SQLite volume facility.

```bash
git clone --branch experiment/native-modality-v5 --single-branch https://github.com/ilbertt/reflex
cd reflex
git config core.hooksPath .githooks
python3.12 -m venv .venv
.venv/bin/pip install 'torch>=2.8' numpy safetensors==0.8.0 unicorn==2.1.4 pytest==9.2.0
tmux new-session -s reflex-v5-replay -e "REFLEX_V5_PYTHON=$PWD/.venv/bin/python" 'bash experiments/native_modality_v5/reproduce.sh'
```

The V5 pack restores under `experiments/native_modality_v5/.runs/evidence`. It includes 46 inference exports, the complete frozen corpus, all primary and supplementary generations, handler registrations, failure records and verification traces. The separate v4 pack supplies the exact checkpoints for the initial diagnostic and the warm-start control. The v5 archive SHA-256 is `4ad54a7ec2278381cc16e6d4b1d9170bbcbd362da005399dda87192649a8d7cb`. Each logical file also has its own checksum. [V5 evidence release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v5-evidence) · [Manifest](results/artifact-manifest.json) · [V4 prerequisite release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v4-evidence)

## Run a fresh policy change

After hydration, this command generates both requests anew using the seed-42 direct numerical model. It creates a new synthetic volume, processes images under changing virtual CPU and memory availability, reopens the same pending queue, requests a different preview policy and tests rejection of an invalid edit. The demonstration prints the score for each phase. Options include `thumbnail`, `priority`, `archive` and `cross`. The specific adapter and request determine whether the attempt succeeds.

```bash
tmux new-session -s reflex-v5-demo '.venv/bin/python -m experiments.native_modality_v5.demo --adapter experiments/native_modality_v5/.runs/evidence/models/direct-42/adapter.safetensors --scenario thumbnail --device cpu --out /tmp/reflex-v5-demo.json'
```

## Repeat the GPU fits

The official RunPod connector accepts [the measured pod configuration](infra/pod.json). Check current availability, prices and budget before creating a pod. On a CUDA machine with the selected PyTorch image, clone the public branch, enable the hooks and run the complete workflow from the repository root. Set `REFLEX_V5_OUT` to a new directory for the new run.

```bash
git config core.hooksPath .githooks
tmux new-session -s reflex-v5-train 'bash experiments/native_modality_v5/infra/retrain.sh'
```

The script restores the public v4 initializer directly from GitHub. All other primary event-model weights are fitted on the synthetic v5 training partition. The original owner backup lives at `~/Reflex-Archives/native-modality-v5/`. Its archive parts and `gpu-files.sha256` preserve the 178 GPU output files. The portable training artifacts are final inference weights; a full training repeat starts from the recorded seed. GPU and CPU can choose different opaque object handles when their visible features tie. The replay verifies the stored GPU action streams exactly and reports fresh CPU differences separately.

[Event ABI and limits](EVENT_ABI.md) · [Controller comparison](MODEL_PROTOCOL.md) · [Frozen cases](SUITE.md) · [Shifted event distributions](STRESS.md) · [Runtime audit and roadmap](ROADMAP.md)
