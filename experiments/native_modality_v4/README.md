# Reflex v4

A model can install a storage policy through integer commands, leave it running for new arrivals, and modify it while preserving files. Three trained seeds composed two held-out move/name policies using generated executable objects. Broader unfamiliar policies remained unsolved. [Results and limitations](REPORT.md) · [Experiment log](PROGRESS.md) · [Measurements](results/metrics.json)

## Replay from GitHub

Use Python 3.12 with the [v1 dependencies](../native_modality_v1/requirements.txt), NumPy, Cargo, curl, Git and tmux. The launcher fetches the research release, checks the SHA-256 of every restored file, and builds the numerical linker. It executes all recorded actions, regenerates the verified corpus, checks aggregate metrics, and runs fresh CPU predictions from the small trained exports. Replaying saved 7B answers requires only their recorded IDs or assembly. Fresh predictions from those weights require the GPU instructions below.

```bash
git clone --branch experiment/native-modality-v4 --single-branch https://github.com/ilbertt/reflex
cd reflex
git config core.hooksPath .githooks
python3.12 -m venv .venv-v4
.venv-v4/bin/pip install -r experiments/native_modality_v1/requirements.txt numpy
REFLEX_V4_PYTHON="$PWD/.venv-v4/bin/python" tmux new-session -s reflex-v4-replay 'bash experiments/native_modality_v4/reproduce.sh'
```

The public pack restores into `experiments/native_modality_v4/.runs/evidence`. Its 143 paths contain the frozen v3 input corpus, v4 synthetic teacher trajectories, raw screen and transfer answers, every storage rollout, cold verification receipts and 34 inference exports. For example, `storage/interactive_memory-42/adapter.safetensors` is the standalone recurrent controller for the successful live demonstration, and `transfer/progressive.safetensors` is a LoRA adapter requiring the pinned 7B base. The runtime can reopen a saved synthetic volume without either model. [Manifest with paths and per-file SHA-256](results/artifact-manifest.json) · [Research release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v4-evidence)

## Fresh generation and retraining

The official RunPod connector accepts [the measured pod configuration](infra/pod.json). Check live inventory, price and budget before creating it. In a development checkout on the GPU, install the versioned Git hooks and run the following in tmux. The script installs dependencies, fetches and verifies both public backbones, reruns the assembly screen, applies its transfer gate, fits the storage conditions, and repeats all final tests and cold-encoder checks. The measured A40 had 46,068 MiB VRAM; peak allocated memory in the 7B transfer fits was approximately 29 GiB.

```bash
git config core.hooksPath .githooks
tmux new-session -s reflex-v4-train 'bash experiments/native_modality_v4/infra/retrain.sh'
```

To run the public seed-42 storage model again after restoring evidence, use a fresh directory on the GPU containing a copy of the inference adapter. This writes fresh records, including the two-stage live session on a real local SQLite volume. Each arrival worker reopens the volume in an independent process.

```bash
out=$(mktemp -d)
cp experiments/native_modality_v4/.runs/evidence/storage/interactive_memory-42/adapter.safetensors "$out/"
python -m experiments.native_modality_v4.controller evaluate --device cuda --output "$out"
```

The private owner archive is `~/Reflex-Archives/native-modality-v4/`. `preliminary.tgz` contains both resumable 7B optimizer checkpoints, `primary.tgz` and `effects.tgz` contain the original research outputs, and `gpu-files.sha256` records the original GPU file hashes. The public release contains only allowlisted research evidence and inference tensors. Base weights can be retrieved from the pinned public revisions using [bootstrap.sh](infra/bootstrap.sh).

[Initial preregistration](PREREGISTRATION.md) · [Storage protocol](STORAGE_ABI.md) · [Reviewed splits](corpus/REVIEW.md) · [Two-clause experiment](effects/PROTOCOL.md) · [Kernel responsibilities](KERNEL_RESPONSIBILITIES.md)
