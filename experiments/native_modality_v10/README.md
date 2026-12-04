# Reflex v10 — standalone computational workspace

Reflex boots a protected x86-64 guest with four empty user-object slots. A guest-resident Qwen transformer or a compact neural controller generates a numerical program from a human request. A trusted compiler validates and seals the program; subsequent arithmetic and collection operations execute in ring 3 without inference. The recorded session builds a calculator, retains its result across an edit, and combines two independently generated objects into a filtered sum of squares. Unfamiliar instructions remain unreliable. [Report](REPORT.md) · [Measured results](results/metrics.json)

## Boot and use the machine

Download the [standalone ELF](https://github.com/ilbertt/reflex/releases/download/native-modality-v10-evidence/reflex-v10.elf). The file is 508,060,160 bytes. Its SHA-256 is `deaa8e32c4472db4a3cdb146f4efce3e7ca0823bfd53c2fbf8c814c18799d8d8`. All runtime model parameters are in the file. QEMU is sufficient for direct use:

```bash
qemu-system-x86_64 -machine pc -accel tcg -cpu max -smp 1 -m 2048M \
  -kernel reflex-v10.elf -nodefaults -nic none -display none \
  -monitor none -no-reboot -serial stdio
```

At `REFLEX10 READY`, type `/echo` once if using direct serial. This walkthrough begins with a fresh Qwen generation, then permits the hierarchy to edit and reuse the object:

```text
/mode 1
Add x and y.
/run 6 9
/mode 3
Add x to the previous result.
/run 4 0
Add x to the previous result.
/run -3 0
/after 20 5 0
```

The measured results were **15, 19, 16, 21**. The identical second request reused the installed revision after successful execution. The timer invoked it again with no model call. To see the collection utility, begin a new session or use `/reset`:

```text
/mode 1
Sum only items greater than 3.
/fold -3 2 3 4 7
/use 1
/mode 7
For each item, square the output of object zero and add it to the accumulator.
/fold -3 2 3 4 7
```

The first object returned 11 and the linked computation returned 65. Mode 7 explicitly chooses the separately trained Qwen caller head. The head emits the two calls, multiplication and accumulation. Changing the callee invalidates an older caller. Only in-boot personalization was tested. [Recorded session](https://github.com/ilbertt/reflex/releases/download/native-modality-v10-evidence/standalone.cast) · [Numerical ABI and modes](machine/README.md)

From a checkout, the optional standard-library console provides local echo and a `/quit` command. The demo driver records actual serial traffic and rejects networking, model libraries and all child launches except the selected QEMU process.

```bash
python3 -S -m experiments.native_modality_v10.console reflex-v10.elf
python3 -S -m experiments.native_modality_v10.demo --image reflex-v10.elf --out /tmp/reflex10-demo
```

## Restore and reproduce

Use Python 3.12 and the v9 pinned numerical environment, Clang with x86-64 support, lld, llvm-objcopy and QEMU. Reference builds used Homebrew LLVM/lld 23.1.5 and QEMU 11.1.1 on an M3 Pro. A hardware-class UEFI build also needs mtools 4.0.50 and OVMF.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiments/native_modality_v9/requirements.txt
export REFLEX_V10_PYTHON="$PWD/.venv/bin/python"
v=experiments/native_modality_v10
bash "$v/reproduce.sh" all
```

| Mode | Work performed |
|---|---|
| `restore` | Verify the research archive and standalone ELF; recover exact Qwen tensors and tokenizer directly from the ELF. |
| `demo` | Fresh disconnected generation, personalization, timer, checked object calls, and final-image protection tests. |
| `learning` | Refit and replay primary, paired and caller heads; verify C readouts, routing, distillation, recall and archived cross-platform arithmetic. |
| `guest` | Rebuild and boot, exercise a separately labelled conformance fixture, run the held panel, executable-recall/feedback studies, linked callers and ordinary parameterized routine comparison. |
| `profile` | Repeat frozen Qwen cold, prefix-reuse and optional SSSE3 kernel-control comparisons on the current host and in QEMU; compare to the archived native Linux outputs. |
| `source` | Recompute feature banks from the pretrained source and reproduce the stock textual diagnostic. Use `REFLEX_V10_TORCH_DEVICE=mps` on the reference Mac. |
| `firmware` | Rebuild a GPT/FAT32 UEFI disk as a regular file and run the actual model through OVMF. |
| `all` | Disconnected demo, learning checks, fresh builds, full guest evaluations and profile replay. Upstream source regeneration and firmware packaging can be repeated independently. |

Use `REFLEX_V10_STRICT_ELF=1` for byte-identical checks on the reference toolchain. Set `REFLEX_V10_OUTPUT` to retain fresh timing/rollout files. `REFLEX_V10_JOBS=1` reduces concurrent emulated machines. Several GiB of temporary storage are needed for the builds. Timing is hardware dependent. For native x86 profiling on an authorized Linux process, use the [CPU-only reproduction instructions](perf/README.md). Routine replay does not provision infrastructure.

The 14,731,201-byte research archive contains 142 verified paths for model readouts, training and held data, complete model and guest outcomes, the independent Linux measurements and platform receipts. SHA-256 is `d119219885f0532d7ba7286c53d54d6d22d572711d34d6e86752a28a5643c77b`. The two boot images are separate release assets. [Evidence release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v10-evidence) · [Per-file manifest](results/artifact-manifest.json) · [Runtime responsibility audit](MACHINE.md)

## UEFI and physical testing

The [compressed UEFI medium](https://github.com/ilbertt/reflex/releases/download/native-modality-v10-evidence/reflex-v10-uefi.img.zst) is an ordinary disk-image file. It was booted read-only under OVMF, with a temporary firmware variable file, no guest networking and no direct `-kernel` loader. Its SHA-256 is `d0818025f486c9a7d7cad45d79cd737d0c2847d9322d721d975981b35485a641`. The uncompressed file is 544,210,944 bytes, SHA-256 `24eae59a2e4b68033a46cf2a8720a9d9165108c0c4684a731b35cf20b1380d29`.

```bash
zstd -d reflex-v10-uefi.img.zst -o /tmp/reflex-v10-uefi.img
python3 -S -m experiments.native_modality_v10.machine.firmware_verify \
  --image /tmp/reflex-v10-uefi.img --firmware-dir /opt/homebrew/share/qemu \
  --prompt 'Add x and y.' --x 6 --y 9 --expected 15 --out /tmp/reflex10-uefi.json
```

No physical machine was authorized for boot. The proposed first lab target has SSSE3, x86-64 long mode and NX, 2 GiB RAM, a compatible physical memory map, legacy interrupt/timer support and a board-correct COM1 serial connection. The native Linux experiment measured CPU inference only. [Tested RAM grid and first-board plan](machine/README.md)
