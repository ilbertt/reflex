# Reflex v22 · Transferring programming intelligence

[Findings](REPORT.md) · [Transfer analysis](TRANSFER_ANALYSIS.md) · [Protocol](RESEARCH_PLAN.md) · [Data](DATASET.md) · [Architecture](ARCHITECTURE.md) · [Training](TRAIN.md) · [Evidence release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v22-evidence)

Reflex accepts a human request and attempts to build a program as a stream of numerical actions in a checked machine. V22 isolates how request wording, control-flow familiarity, numerical encoding and transformer adaptation affect the first proposal. This is a research system for emulation only.

## Boot and inspect the negative demonstration

Use a graphical emulation host with x86-64 QEMU, Python 3.11 or newer and curl. Work only on a fresh regular-file virtual disk.

```bash
python3 -m experiments.native_modality_v22.guest.assets restore .runs/v22
python3 -m reflex.workspace .runs/v22/reflex-v22.elf .runs/v22/mine.raw --new
```

The [resident guide](guest/README.md) defines the direct-only command and scoped confirmation. The eight dialogues each used a separate empty disk. Watch [attempt four](https://github.com/ilbertt/reflex/releases/download/native-modality-v22-evidence/direct-3.mp4) for a valid graph that passed five public checks and [attempt six](https://github.com/ilbertt/reflex/releases/download/native-modality-v22-evidence/direct-5.mp4) for a second valid but incorrect proposal. Both were rejected. No scored application was installed. Earlier commands remain available for the [historical controls](../native_modality_v21/guest/README.md). Never downgrade a graph disk for writing.

## Verify the published version

Use an authorized Boat host, system Python 3.12 with NumPy and a separate CPU PyTorch environment with torch 2.6.0 and transformers 4.51.3. Install git, curl, a C11 toolchain, clang, lld, LLVM, mtools, zstd, QEMU system x86, SeaBIOS, ipxe-qemu and OVMF as for v21. Allow 40 GB of scratch space. QEMU_ROM should contain edk2-x86_64-code.fd and edk2-i386-vars.fd linked to the 4 MiB OVMF pair. Keep assertions enabled.

```bash
git clone --branch native-modality-v22-evidence https://github.com/ilbertt/reflex.git replay22
cd replay22
git config core.hooksPath .githooks
export TORCH_PYTHON=/home/user/env/bin/python QEMU_ROM=/home/user/rom
tmux new-session -d -s prior 'bash experiments/native_modality_v20/baseline.sh /home/user/base > /home/user/prior.log 2>&1'
tmux capture-pane -pt prior
# Wait for the predecessor to finish, or reuse its verified run and matching checkout.
tmux new-session -d -s verify 'bash experiments/native_modality_v22/reproduce.sh /home/user/final22 /home/user/base/run /home/user/base/source > /home/user/verify.log 2>&1'
tmux capture-pane -pt verify
```

The [replay](reproduce.sh) checks [SHA-256 digests](results/SHA256SUMS), restores the pinned v21 experience and prior kernel inputs, regenerates all four phrasings and tests from the steward sources, rebuilds the training sets, reruns graph round trips, selection, search, correction, transfer and causal checks, and compares decisions. It refits the CPU guest and checks both images, eight fresh direct inferences, isolation, recovery, rollback and compatibility. Inspect guest.log in the output directory and require verification.json plus successful exit. Host model outputs come from the GPU archives. The [GPU repeat](results/repeat.json) is a separate fresh reload and same-device refit. This does not claim cross-device reproducibility.

The optional REFLEX_V22_CACHE selects an asset directory with the same digest checks. The publication workflow uses this option for a clean anonymous checkout before tagging. It then verifies public main, tag, release and downloads, including reconstruction of both boot images from the public bundle. The [clean receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v22-evidence/clean-checkout-verification.json) is separate from the verified commit.

## Archive contents

* experience22.tgz contains the steward data, exclusion and overlap results, training subsets and CPU student input. The underlying 100k archive remains in the v21 release.
* models22.tgz contains the model plans, fitted numerical adapters, text changes, development checkpoints, training traces and earlier-seed diagnostic replays. Only the trainable parameters are exported. The frozen weights come from the pinned public revisions in gpu.py.
* predictions22.tgz contains raw free predictions, separate oracle runs and the representative fresh generation and refit. Conventional outputs are untrusted offline data and must only enter the bounded interpreter.
* research22.tgz preserves the public decisions, correction and search traces, hidden outcomes, contingency tables, model diagnostics and aggregate analysis. Issued test items can only serve as retrospective evidence now.
* live22.tgz includes the resident weights, virtual workspaces, frame sequences, receipts and interruption tests. All eight direct-0 through direct-7 recordings use six captured frames per second. recovery22.tgz contains the earlier compatibility suites.
* reflex-v22-images.tar.gz restores ELF and UEFI media against the pinned public v11 tensor base. The restored images must match [images.json](results/images.json).
