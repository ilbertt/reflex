# Reflex v18 · Symbolic native programming

[Findings](REPORT.md) · [Graph ABI](GRAPH.md) · [Evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v18.1-evidence) · [Fresh request failure](https://github.com/ilbertt/reflex/releases/download/native-modality-v18.1-evidence/primary.mp4) · [Familiar control](https://github.com/ilbertt/reflex/releases/download/native-modality-v18.1-evidence/seen.mp4)

## Boot the graphical machine

From the repository root on a graphical emulation host with Python 3.11+, QEMU x86-64, curl and about 4 GiB free, restore both images by SHA-256. The bundle reuses the pinned public v11 tensor region. The [manifest](results/images.json) covers the fully reconstructed images. Never pass a physical disk. Use a new marked virtual disk, or a copy when upgrading from v17.

```sh
python3 -m experiments.native_modality_v18.assets restore .runs/v18
python3 -m reflex.workspace .runs/v18/reflex-v18.elf .runs/v18/work.raw --new
```

For the familiar training control type the following lines individually. The numbers after /graph select the worker and column. The admission example is 2, −3, 4 and 0. Check the proposal and results before saving. One example cannot prove the algorithm.

```text
/table 0 1 1 4
/row 0 6 13 1
/row 0 -2 14 0
/row 0 4 15 1
/row 0 0 16 0
/row 0 0 17 0
/graph 0 0 Count how many values in xs are negative.
/admit 1
/row 0 -5 18 1
/persist
/graph 0 0 Total only the positive entries in xs, counting repeats.
/admit 6
/persist
```

Wait for a successful disk status after each save. Restart with the same command minus `--new`. Enter `/previous` to stage the count, `/recover` to restore the sum, then `/row 0 3 19 1`. The control gives **13**. No external inference is attached. For a fresh trial use a separate empty disk and the [fixed dialogue](guest/demo.py). The fresh trial failed and the control used known prompts.

## Independent computational replay

Use a fresh anonymous checkout on Boat, Ubuntu x86-64 with Python 3.11 or 3.12. Install git, curl, clang, lld, llvm, build-essential, mtools, zstd, ffmpeg, python3-numpy, qemu-system-x86, seabios, ipxe-qemu and ovmf. Use an isolated CPU PyTorch environment with torch 2.6.0, transformers 4.51.3, accelerate 1.6.0, NumPy below 2.3 and safetensors. Set TORCH_PYTHON to its absolute interpreter path. Set QEMU_ROM to a directory with edk2-x86_64-code.fd and edk2-i386-vars.fd linked to the OVMF_CODE_4M.fd and OVMF_VARS_4M.fd files. Leave assertions enabled.

```sh
git clone --branch native-modality-v18.1-evidence https://github.com/ilbertt/reflex.git replay18
cd replay18
git config core.hooksPath .githooks
bash experiments/native_modality_v18/reproduce.sh /home/user/new-replay
```

Use a new absolute scratch path. The script downloads the [pinned public assets](results/SHA256SUMS), restores the historical evidence, checks the corpus, rescoring, guest, storage, protection and concurrency, and writes verification.json outside the checkout. It **rescores** GPU outputs and runs new guest inference. It does not retrain the language or controller models. The release includes the paired data, all GPU outputs and adapters in gpu.tgz, recorded programs and failures in detail.json.gz and devices.json, raw emulation records and disks in live.tgz, image fragments and captures. The MP4s encode captured frames at six frames per second. Timing measurements use the actual emulation logs.

## Optional model regeneration

Use [the learning protocol](LEARN.md) on RunPod within a confirmed allowance. Transfer the verified pairs and the compatible Linux x86-64 VM library compiled on Boat. The following commands assume those paths, an empty output directory and the v17 GPU dependencies. Run the pilot first. Stop if preservation or pilot gates fail.

```bash
set -eu
p=experiments.native_modality_v18
args=(--pairs /root/pairs.json --vm /root/machine.so --out /root/models)
python -m "$p.learn" "${args[@]}" --model small --stage pilot --seed 18
python -m "$p.guest.fit" /root/pairs.json /root/models/guest
for m in small coder; do
  python -m "$p.learn" "${args[@]}" --model "$m" --stage full --seed 18
  if [[ $m == small ]]; then
    python -m "$p.learn" "${args[@]}" --model small --stage full --seed 19
  fi
  python -m "$p.baseline" --model "$m" --pairs /root/pairs.json --out /root/models/baseline --seed 18
done
python -m "$p.memory" /root/pairs.json /root/models
OPENBLAS_NUM_THREADS=1 python -m "$p.devices" /root/devices.json
```

Keep regenerated outputs separate. Floating-point kernels, sampling and timing need not match. On Boat, use score, diagnostics, stress and audit_devices as in reproduce.sh to evaluate a new run without replacing the archived data.

## Storage revision and supplementary checks

The original v18 guest timed out while polling the ATA flush path. Use the v18.1 tag and the checksums in this checkout. The replay restores the earlier failure media, tests the revised driver, then exercises 60 saves on three copies. The v18.1 release includes a supplementary post-hoc timing audit. To repeat it after the main replay, use the matching source checkout and run `PYTHONPATH=. python3 /home/user/new-replay/budget_audit.py /home/user/new-replay`. Compare with the adjacent budget_audit.json file. These checks do not regenerate GPU outputs.
