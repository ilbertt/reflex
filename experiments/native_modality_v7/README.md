# Reflex v7 — execution lifecycle and bootable numerical device

A learned score program now decides when to wake a real worker queue. The same four-result ABI runs in a freestanding x86 guest where a model-selected deadline can arm a virtual hardware timer. The model runs on the host. The guest validates numerical commands, emits a bounded executable, runs it in ring 3 and returns numerical observations over serial. [Results and limitations](REPORT.md) · [Responsibility audit](ARCHITECTURE.md)

## Restore and reproduce

Start in the root of a clean checkout of `experiment/native-modality-v7`. The reference machine ran Python 3.12.1, NumPy 2.5.5, PyTorch 2.15.0, safetensors 0.8.0, Clang and lld 23.1.5, and QEMU 11.1.1. Install a native C compiler for the worker. Guest builds additionally require Clang with the i386 target, LLVM lld and `qemu-system-x86_64` or `qemu-system-i386` on PATH. The host measurements are from macOS ARM64. Other hosts can have different timing and BLAS rounding.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiments/native_modality_v7/requirements.txt
export REFLEX_V7_PYTHON="$PWD/.venv/bin/python"
bash experiments/native_modality_v7/reproduce.sh all
```

| Command from the repository root | Runs |
|---|---|
| `bash experiments/native_modality_v7/reproduce.sh restore` | Restore checked v6/v7 inputs from public releases. |
| `bash experiments/native_modality_v7/reproduce.sh host` | Regenerate learning outputs, replay both paired matrices and pilot records, run new workers, verify deadline, state preservation and cold policy loading. |
| `bash experiments/native_modality_v7/reproduce.sh guest` | Rebuild twice, boot the released and rebuilt images, exercise protection, repeat all fresh model/IRQ panels and apply short edits. |
| `bash experiments/native_modality_v7/reproduce.sh refit` | Fit the nine primary models again and check every coefficient against the reference Mac export. |
| `bash experiments/native_modality_v7/reproduce.sh all` | Both tracks, partial-edit panel, and aggregate metric verification. |

The default verifier uses the exported adapters. The separate refit checks bitwise identity in the reference numerical environment. Set `REFLEX_V7_PYTHON` to an existing interpreter if it already has these packages. The release manifest validates the archive and each restored file. The 129 logical evidence files, 21 safetensors exports (including supplemental coefficient files), boot image, datasets and raw runs live under the ignored `.runs/evidence/` directory after restoration. The archive is 42,935,383 bytes. SHA-256 is `0e8a85f27f0b71f096a932f5dd20ded0089599df319071373eb022c736e49bdb`. [GitHub evidence release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v7-evidence) · [Checksums by path](results/artifact-manifest.json)

## Run the two demonstrations

After restoring, the following commands generate a fresh policy on the host. The first runs two real CPU workers. Substitute `pair-independent.json` for the failed independently worded change. Its incorrect dispatches remain observable even when every job completes correctly.

```bash
m=experiments.native_modality_v7
v=experiments/native_modality_v7
data=$v/.runs/evidence
python -m "$m.lifecycle.demo" --adapter "$data/learning/typed-42" \
  --policies "$data/learning/pair-canonical.json" --output /tmp/reflex-v7-host-demo
```

The second command boots the image, asks the model to construct an initial policy, then asks a graph-aware model to change just the maximum wait. The guest determines when to wake from the installed graph, once under each revision.

```bash
python -m "$m.short_change" --data "$data" --image "$data/guest/reflex-v7.elf" \
  --edit 'Set the maximum wait to 73 ms.' --out /tmp/reflex-v7-guest-edit.json
```

To run the repeated host timing study anew, select a new output directory for each wording. The benchmark uses archived numerical streams to exclude inference from dispatch latency. The live demo includes actual generation and modification.

```bash
python -m "$m.lifecycle.benchmark" --policies "$data/learning/pair-canonical.json" \
  --legacy "$v/results/legacy.json" --output /tmp/reflex-v7-new-matrix
python -m "$m.guest_lifecycle" --models "$data/learning" --image "$data/guest/reflex-v7.elf" \
  --adapter typed-42 --wording independent --out /tmp/reflex-v7-guest-wording.json
```

Use the activated Python environment for the `python` commands above. Exact QEMU launch flags, frame layout, status codes, timer event payload and offline-reference boot tests are in the [guest protocol](guest/README.md). The [host mechanism and numerical controls](lifecycle/README.md), [training and exports](learning/README.md), [partial edits](edits/README.md), [aggregate metrics](results/metrics.json) and [progress record](PROGRESS.md) describe their respective execution paths.
