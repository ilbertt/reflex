# V23 · Preserving programming intelligence

[Plan](RESEARCH_PLAN.md) · [Architecture](ARCHITECTURE.md) · [Representation ladder](REPRESENTATIONS.md) · [Paired programs](DATASET.md) · [Historical audit](V22_AUDIT.md) · [Guest](guest/README.md) · [Training](TRAIN.md)

This milestone isolates numerical transcription from program invention. R4 uses elementary stack actions, lowered through G18 to checked R16. The standalone guest uses a separately trained scalar subset. The CPU replay below independently rebuilds data, fits the tiny and guest models, rescales no scores, executes archived host proposals and runs the disconnected system checks. It does not rent a GPU.

## Public replay on Boat

Use an authorized sandbox with included credits. Keep untrusted guest disk data inside the sandbox. Start an ordinary tmux session, use a fresh working directory with sufficient disk space and run

```bash
set -euo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0
unset GH_TOKEN GITHUB_TOKEN
sudo apt-get update -qq
sudo apt-get install -y --no-install-recommends git python3 tmux clang lld llvm curl mtools zstd ffmpeg build-essential python3-numpy qemu-system-x86 seabios ipxe-qemu ovmf
mkdir -p rom
ln -s /usr/share/OVMF/OVMF_CODE_4M.fd rom/edk2-x86_64-code.fd
ln -s /usr/share/OVMF/OVMF_VARS_4M.fd rom/edk2-i386-vars.fd
export QEMU_ROM="$PWD/rom" TORCH_PYTHON="$PWD/env/bin/python" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv venv --python /usr/bin/python3 env
uv pip install --python "$TORCH_PYTHON" --torch-backend=cpu torch==2.6.0 transformers==4.51.3 accelerate==1.6.0 'numpy<2.3' safetensors
uv pip install --python "$TORCH_PYTHON" matplotlib==3.10.3 'numpy<2.3'
git -c credential.helper= clone --branch native-modality-v23-evidence https://github.com/ilbertt/reflex.git independent
cd independent
git config core.hooksPath .githooks
bash experiments/native_modality_v20/baseline.sh "$PWD/../base"
bash experiments/native_modality_v23/reproduce.sh "$PWD/../final23" "$PWD/../base/run" "$PWD/../base/source"
cat ../final23/verification.json
```

The baseline reproduces the pinned v19 release including its older dependencies. Subsequent steps restore historical guest students and reconstruct the v23 ELF and UEFI images with the v11 binary base. For pre-release testing only, REFLEX_V23_CACHE may point to a local mirror. The same tracked SHA-256 manifest applies. A receipt belongs to the commit it names, so publish that file separately after replay.

## Evidence layout

The [release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v23-evidence) supplies the following files. Verify SHA256SUMS before use. The standard script also audits paths and credentials before extraction.

* experience23.tgz contains the paired programs, split records, goal inputs, training schedules and tiny CPU control.
* models23.tgz and predictions23.tgz contain separate safetensors exports and raw numerical and conventional research outputs. Restore both into the same empty root. The base models are retrieved by pinned revision separately.
* research23.tgz holds scoring records, decisions, diagnostics, manifests and failure examples. live23.tgz and recovery23.tgz hold guest attempts, model and recovery evidence. The image bundle is reflex-v23-images.tar.gz. Eight direct recordings cover every request, including failures.
* clean-checkout-verification.json is the independent receipt. The source tag stays unchanged after attachment.

## Run the guest

In a checkout with the v11 base already restored by the replay, run

```bash
python3 -m experiments.native_modality_v23.guest.assets restore .runs/v23
python3 -m reflex.workspace .runs/v23/reflex-v23.elf .runs/v23/test.raw --new
```

Omit --new on restart. Use a disposable regular file and emulation only. The [guest guide](guest/README.md) describes the numerical proposal, scoped confirmation, persistent replacement and tests. The automated panel is the reproducible interface for these trials.
