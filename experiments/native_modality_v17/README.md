# Reflex v17 · native numerical programming

The new decoder predicts ordered R16 instructions, operands, branch and call references and a stop signal. The standalone guest runs a compact numerical student. The pretrained-model comparisons run separately. No reference program is passed to the guest.

[Results and limitations](REPORT.md) · [Research release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v17-evidence) · [Numerical ABI](../native_modality_v16/abi/README.md) · [Training](train/README.md) · [Synthetic devices](DEVICES.md)

![Maximum after restoring, changing column and adding a record](results/illustration.png)

The **A** value at the bottom left is the worker result. The right-hand panel is a separate v15 report region. This maximum example was selected after scoring. Both preregistered sum-to-squares trials with new wording failed. The same task succeeded on known wording.

| Recording | What to look for |
|---|---|
| [First wording](https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/primary.mp4) | Invalid program and rejected example |
| [Alternate wording](https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/alternate.mp4) | No installation when the proposed calculation fails |
| [Training-prompt control](https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/seen.mp4) | A new sum program, an edit to a sum of squares and a restored result of 90 |
| [Post-hoc demonstration](https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/illustration.mp4) | Two maximum requests, changing the bound input column, disk recovery and a new result of 81 |

The recordings sample actual QEMU framebuffer updates. Frame durations are clipped for readability. Use the raw receipts for timings. Only synthetic data is shown.

## Use the standalone machine

Stay under emulation. Use a graphical QEMU system x86-64 build, Python 3.11+ and room for a 2 GiB VM. The recorded machine maps 523,005,952 bytes. The HP EliteDesk is deferred. Commands below assume a checkout of this branch and a remote environment with display access.

```sh
v=experiments/native_modality_v17
url=https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence
mkdir -p "$v/.runs/desk"
(cd "$v/.runs/desk" && curl -fsSLO "$url/reflex-v17.elf" && grep '  reflex-v17.elf$' ../../results/SHA256SUMS | sha256sum -c -)
python3 -m experiments.native_modality_v16.desktop "$v/.runs/desk/reflex-v17.elf" "$v/.runs/desk/personal.raw" --new
```

The unchanged v16 launcher creates a marked 4 MiB regular file. Only use a new file in a trusted directory. Never attach a physical disk. The guest draws its own interface, accepts keyboard and pointer input, runs the model and owns the virtual disk. After the first boot omit `--new`. For UEFI use [reflex-v17-uefi.img](https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/reflex-v17-uefi.img) in place of the ELF and add `--firmware /path/to/rom`. The read-only boot image stays separate from the data file.

Type the following one line at a time in the guest with a US keyboard. The example uses a familiar algorithm and two independently written requests.

```text
/table 0 1 1 4
/row 0 9 20 1
/row 0 23 17 1
/row 0 -4 42 0
/program 0 0 Find my largest measurement or zero for no data.
/admit 4
/row 0 29 28 0
/program 0 1 Return the maximum reading, defaulting to zero.
/admit 4
/row 0 30 57 1
/persist
```

The two arguments after `/program` are the job ID and column. The model emits numerical rows. Job A starts on column X and then moves to Y. Confirm the intended answer to the guest's fixed example [2, −3, 4, 0] at state 5. The maximum is 4. Expect **23 → 29 → 42 → 57** on the live rows. If no valid program is offered, cancel. An example match alone gives weak assurance. Check actual behavior before saving.

Wait for `DISK16 1 G 0 57416 0` with positive generation G. Close QEMU, boot the same disk again without `--new`, enter `/row 0 47 81 1` and check for **81**. Use `/jobs` to see the worker counters. Saves are explicit. `/previous` stages the prior generation. `/recover` reloads the newest valid one. [Detailed controls](../native_modality_v16/README.md).

The release contains each recording's matching .raw file. Use a writable copy of [illustration.raw](https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/illustration.raw) or [seen.raw](https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/seen.raw) without `--new`. The controlled sum test saves a **paused** scheduler, so use `/resume` before automatic updates. Verify downloads against [SHA256SUMS](results/SHA256SUMS). Do not use an older guest to open the worker extension.

## Repeat the verified experiment

The public release separates the [833-file evidence archive](https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/native-modality-v17-evidence.tar.gz) from [15 adapter files](https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/reflex-v17-adapters.tar.gz). The archive contains frozen GPU predictions, features, paired sources, numerical programs, trials, failures, guest export, disks and frame samples. Text diagnostic outputs are untrusted data. Do not execute them. The later stress result is versioned in [results/stress.json](results/stress.json). Old Qwen tensors are restored from the pinned v11 base. The 7B checkpoint is not embedded in the guest. See the [base license](../native_modality_v9/infer/LICENSE-Qwen.txt) and [Limine notice](../native_modality_v10/machine/LICENSE-Limine.txt).

On Boat use a fresh public clone and new absolute directories. Tested with Ubuntu 24.04, Python 3.12, NumPy, Clang/LLD/LLVM 18, GCC, mtools, Git, curl, FFmpeg and QEMU 8.2 with SeaBIOS and OVMF. QEMU_ROM contains edk2-x86_64-code.fd and edk2-i386-vars.fd linked to OVMF_CODE_4M.fd and OVMF_VARS_4M.fd. A CPU environment with torch 2.6.0 and transformers 4.51.3 runs four tiny-model tests. Set TORCH_PYTHON to its Python executable.

```sh
set -eu
v=experiments/native_modality_v17
r=/tmp/r17-original
d=/tmp/r17-new
bash "$v/reproduce.sh" restore "$r"
bash "$v/reproduce.sh" adapters "$r"
bash "$v/reproduce.sh" inputs "$d"
bash "$v/reproduce.sh" corpus "$d" "$d/v16/original"
bash "$v/reproduce.sh" score "$d" "$r/original"
bash "$v/reproduce.sh" build "$d"
bash "$v/reproduce.sh" live "$d"
bash "$v/reproduce.sh" legacy "$d"
bash "$v/reproduce.sh" audit "$d" "$r/original"
cat "$d/receipt.json"
```

This procedure verifies file hashes, rebuilds and checks the pairs, rescores archived predictions, executes the numerical and textual diagnostics, repeats repair and device trials, rebuilds both images and reruns the isolated workspace and legacy tests. It does **not** retrain GPU models or regenerate their predictions. The guest produces fresh numerical instructions after every cold start that receives a new request. Restoration itself requires no inference.

For a new training run, send only the verified pairs to RunPod. Use CUDA PyTorch 2.4.1, Transformers 4.51.3, huggingface-hub 0.36.2, Accelerate 1.6.0, safetensors and NumPy. Follow [training commands](train/README.md) and [portable fit](guest/README.md). Run each backbone's full sweep with seed 17 and repeat only structured and lora at seed 37. Store the portable fit in models/guest. Keep the two adapter archives separate from the scoring checkout. Retraining can vary by hardware and library. See [the replay receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/clean-checkout-verification.json) for the precise checks and exclusions.
