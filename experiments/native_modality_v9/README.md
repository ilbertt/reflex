# Reflex v9 — protected x86-64 Qwen machine

The standalone image contains Qwen2.5-0.5B-Instruct with W8A8 arithmetic, the original tokenizer's byte-level merge vocabulary, a trained native action head and a second learned predicate head. The guest accepts human text over serial and directly consumes numerical outputs. A verified program runs in ring 3 and can respond to timer events between requests. The experiment demonstrates the execution path. Its best bounded decoder solved 11/34 independently worded requests. [Research report](REPORT.md) · [Measured results](results/metrics.json)

## Boot without a host model

Download the [standalone ELF](https://github.com/ilbertt/reflex/releases/download/native-modality-v9-evidence/reflex-v9.elf). Its SHA-256 is `019ac9dbc7192104463897ab2143faccedddb23979c2c0311b1ae3af7a33cdac`. QEMU 11.1.1 was used on an ARM64 Mac. The loader enters through Multiboot; the guest switches to x86-64 long mode before running inference or native programs.

```bash
qemu-system-x86_64 -machine pc -accel tcg -cpu max -smp 1 -m 2048M \
  -kernel reflex-v9.elf -nodefaults -nic none -display none \
  -monitor none -no-reboot -serial stdio
```

At `REFLEX9 READY`, type `/echo` once if using the direct serial terminal. Try these three requests, waiting for the timer event after each successful change:

```text
Set the batch floor to 23 ms.
Bump the current batch floor up by 13 ms.
Bind this to user input rather than a worker failure.
```

On the reference boot these created a 23 ms floor, changed it to 36 ms, and subscribed to input while retaining the floor. `/inspect` shows current state, hardware mode and page protections. `/probe 3 2 0 5` executes the installed score on a class-3 job at resource level 2, age 0 and input event 5. `/predicate TEXT` asks the model to generate a separate finite SSA predicate. `/check class resource age event` evaluates its installed code. An optional standard-library console provides a local `/quit` command.

```bash
python3 -S -m experiments.native_modality_v9.console reflex-v9.elf
python3 -S -m experiments.native_modality_v9.demo --image reflex-v9.elf --out /tmp/reflex9-demo
```

The recorded demo allows only a single QEMU launch, blocks sockets and host model-library imports, and sends human text plus terminal observation commands. It includes a refused class change and a valid but incorrect two-field change. [Standalone recording](https://github.com/ilbertt/reflex/releases/download/native-modality-v9-evidence/standalone.cast) · [Grammar and inspection recording](https://github.com/ilbertt/reflex/releases/download/native-modality-v9-evidence/grammar.cast) · [Predicate recording](https://github.com/ilbertt/reflex/releases/download/native-modality-v9-evidence/predicate.cast)

## Reproduction

Use Python 3.12, a host C compiler, LLVM Clang/lld/llvm-objcopy with x86-64 support, and QEMU. The reference direct ELF used Homebrew Clang/lld 23.1.5. The published UEFI ELF used Apple Clang 21.0.0 (clang-2100.1.1.101) with lld 23.1.5. Packaging the UEFI variant also requires mtools; firmware verification uses OVMF. Start from the v9 checkout:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiments/native_modality_v9/requirements.txt
export REFLEX_V9_PYTHON="$PWD/.venv/bin/python"
v=experiments/native_modality_v9
bash "$v/reproduce.sh" all
```

| Mode | Work performed |
|---|---|
| `restore` | Restore the 99-file research archive and standalone ELF; recover verified Q8 model and tokenizer bytes directly from its read-only section. |
| `demo` | Boot the public image and run new isolated hardware checks, fresh generations and pending-job edits. |
| `learning` | Restore v7/v8 comparisons, replay all seeds and numeric controls, verify native arithmetic and refit the nine action and three predicate heads. |
| `guest` | Rebuild standalone and diagnostic variants, compare guest tensors against native execution, run both 34-case guest panels, and exercise predicate generation and state-dependent edits. |
| `source` | Restore original pinned source checkpoints, rerun model selection, quantize anew, compare bytes, verify tokenizer and numerical discrepancies, and execute offline diagnostic baselines. |
| `firmware` | Build and package the 16 MiB-linked variant as an ordinary image file, then boot it read-only via OVMF. |
| `all` | Run research replay, refits, guest builds, both held panels, fresh disconnected demonstration and matched v8/v9 timings. The larger upstream checkpoint study and firmware packaging have separate modes. |

Pass `REFLEX_V9_STRICT_ELF=1` for byte-identical rebuilding on the reference toolchain. `REFLEX_V9_OUTPUT` retains fresh measurement files; the default uses temporary storage. `REFLEX_V9_JOBS=1` runs the guest behavioral panels sequentially if host memory is limited. The guest mode uses multiple temporary 499 MB images; allow several GiB for working storage. To use the optional grammar decoder directly after restoration:

```bash
bash "$v/build.sh" /tmp/reflex9-grammar grammar
python3 -S -m experiments.native_modality_v9.grammar_demo \
  --image /tmp/reflex9-grammar/reflex-v9.elf --out /tmp/reflex9-grammar-demo
```

The full archive is 8,698,552 bytes, SHA-256 `705bb8fbf4b8f521e611f84ff6861836e334cb64cd73e7176a33bd1f22c37027`. It contains adapters, datasets, activation subsets for offline refits, native/guest traces and independent truth-table verdicts. The separate 499,061,232-byte ELF contains the quantized foundation model, so activation caches never need to be attached to a guest. Original pretrained tensors are retrievable from the publishers using pinned revisions and digests. `REFLEX_V9_BOOT` may point to a previously downloaded ELF; the hash is always checked. [Evidence release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v9-evidence) · [Per-file manifest](results/artifact-manifest.json) · [Model sources and licenses](infer/README.md)

## Firmware boot

The [compressed GPT/FAT32 UEFI boot image](https://github.com/ilbertt/reflex/releases/download/native-modality-v9-evidence/reflex-v9-uefi.img.zst) is an ordinary file. It was tested as a **read-only virtual USB device under OVMF**, with no guest filesystem mounted for inference. Its kernel is linked at 16 MiB to avoid a firmware memory hole; its protected model section is identical to that in the direct-boot ELF. Physical hardware was not tested.

```bash
zstd -d reflex-v9-uefi.img.zst -o /tmp/reflex-v9-uefi.img
python3 -S -m experiments.native_modality_v9.guest.firmware_verify \
  --image /tmp/reflex-v9-uefi.img --firmware-dir /opt/homebrew/share/qemu \
  --prompt 'Set the batch floor to 23 ms.' --out /tmp/reflex9-uefi-run.json
```

To reproduce the published firmware disk bytes on the reference Mac, use Apple Clang for the firmware build, LLVM lld 23.1.5, and mtools 4.0.50. The resulting raw disk SHA-256 is `b589796abbd67be874d875f1c72eb546d6b6a76d1df1c39fd12f970164c4dfb2`.

```bash
CLANG=/usr/bin/clang bash experiments/native_modality_v9/reproduce.sh firmware
```

See the [guest protocol, board requirements and migration plan](guest/README.md) for CPU extensions, loader, RAM, UART and interrupt assumptions.
