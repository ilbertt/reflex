# Reflex v21 · Learning the native language of computation

The host controller builds numerical programs row by row. It can propose independent traversals, guards, calls, and loops. It solved **0/64** held-out requests on the first attempt. The guest completed **0/8 guided and 2/8 unguided**. This is an experimental programming and systems release.

[Findings](REPORT.md) · [Plan](RESEARCH_PLAN.md) · [Corpus](DATASET.md) · [Architecture](ARCHITECTURE.md) · [Training](TRAIN.md) · [Metrics](results/metrics.json) · [Release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v21-evidence)

## Boot the guest

Use Python 3.11+, curl and graphical x86 QEMU on an emulation host with a fresh regular-file workspace. Do not use a physical disk.

```bash
python3 -m experiments.native_modality_v21.guest.assets restore .runs/v21
python3 -m reflex.workspace .runs/v21/reflex-v21.elf .runs/v21/mine.raw --new
```

The [guest guide](guest/README.md) explains the resident model, numerical probe inputs and scoped confirmation. Inference and search occur in the guest. To inspect the control that acquired the inventory label counter, watch the [unguided record](https://github.com/ilbertt/reflex/releases/download/native-modality-v21-evidence/unguided-0.mp4) beside the [guided failure](https://github.com/ilbertt/reflex/releases/download/native-modality-v21-evidence/neural-0.mp4). The [counter change](https://github.com/ilbertt/reflex/releases/download/native-modality-v21-evidence/unguided-6.mp4) also used deterministic edits. Confirmation requires the correct first result, worker slot, column, generation and draft hash. No confirmation should be issued for an abstention. Preserve compatible disks and avoid writing a newer volume with an earlier guest.

## Independent replay on Boat

Use a new checkout and at least 40 GB free scratch space. Follow [v19 setup](../native_modality_v19/README.md) for current toolchain prerequisites. The original host used system Python 3.12 with NumPy, clang, lld, LLVM, mtools, QEMU, SeaBIOS and OVMF. TORCH_PYTHON identifies a separate CPU environment with PyTorch 2.6.0 and transformers 4.51.3. Set QEMU_ROM to the directory containing edk2-x86_64-code.fd and edk2-i386-vars.fd for the 4 MiB OVMF image. Use tmux and check exit status. Do not disable Python assertions.

```bash
git clone --branch native-modality-v21-evidence https://github.com/ilbertt/reflex.git replay21
cd replay21
git config core.hooksPath .githooks
export QEMU_ROM=/home/user/rom TORCH_PYTHON=/home/user/env/bin/python
tmux new-session -d -s prior 'bash experiments/native_modality_v20/baseline.sh /home/user/base > /home/user/prior.log 2>&1'
tmux capture-pane -pt prior
# Once base/run/verification.json passes, or reuse that verified scratch tree
tmux new-session -d -s replay21 'bash experiments/native_modality_v21/reproduce.sh /home/user/final21 /home/user/base/run /home/user/base/source > /home/user/replay.log 2>&1'
tmux capture-pane -pt replay21
```

[reproduce.sh](reproduce.sh) verifies [SHA-256 digests](results/SHA256SUMS), reconstructs images, repeats the steward, generator, semantic and layout tests, development selection, error collection, search, hidden scoring, resident fitting, paired cold-boot trials and historical regressions. The optional REFLEX_V21_CACHE points to verified release assets before publication. The guest process writes guest.log in the replay directory. Compare verification.json to the separate [publication receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v21-evidence/clean-checkout-verification.json). The publication run uses a fresh public checkout with checksum-verified cached v21 assets, then separately checks all downloads from GitHub after publishing.

The host process uses archived RunPod predictions. The separate [GPU protocol](TRAIN.md) covers new inference and fitting. The post-lock wording test uses style.py with the projected development requests, then the same frozen heads and diagnose.py to rescore. It cannot influence selection. Generate the three charts from the study metrics and generalization.json with `python3 -m experiments.native_modality_v21.plot STUDY/metrics.json STUDY` in an environment with matplotlib 3.10.3.

## Evidence map

* **experience21.tgz** contains the verified generator stream, training and development cells, steward labels, witnesses, selection and overlap audit. Each compressed JSON line contains the request, actions, labels, traces and provenance. Treat this public panel as retired for blind tuning.
* **gpu21.tgz** contains numerical adapters, rank outputs, original, perturbed and translated modality diagnostics, selected model reload and same-device refit. Use safetensors for parameters. Program-shaped text is untrusted offline data.
* **research21.tgz** contains all decision locks, proposal pools, observations, corrections, raw scores, summaries and figures. The primary numerical trial is wide-4000-21. Data for alternative proposals is separate from the first-attempt decision.
* **live21.tgz** preserves the student weights, all paired requests, raw recordings, failed programs, saved workspaces and interruptions. **recovery21.tgz** preserves compatibility evidence. Sixteen MP4s cover both modes with request indices 0 through 7. Playback uses six frames per second, independent of machine timing.
* **reflex-v21-images.tar.gz** stores differences from the digest-pinned v11 model payload. The restore CLI validates the complete ELF and UEFI bytes. The receipt records the verified source commit and all 22 asset digests.
