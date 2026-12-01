# Zero-App reference assembler

`uasm.bin` contains the unmodified upstream x86-64 `uasm_assemble` implementation, its read-only tables and a 48-byte symbol header. Python calls that routine inside Unicorn with a private stack, a bounded output buffer, read-only source pages, separate writable data pages, a five-second timeout and a 60-million-instruction cap. The resulting application bytes go to the common isolated frame backend. This adapter does not boot the upstream kernel or emulate its device drivers.

The five `apps160/*.uasm` sources and the compiled assembler are MIT-licensed by Alexey Fateev. The upstream license is included in `LICENSE.upstream`. All come from [llm.asm at 31ec3af](https://github.com/alesha-pro/llm.asm/tree/31ec3af03ce17c3179488357e24adcf0b3db738e/06-zero-app-os).

To rebuild from the experiment directory with NASM 2.16.03,

```bash
git clone https://github.com/alesha-pro/llm.asm /tmp/reflex-llm-asm
git -C /tmp/reflex-llm-asm checkout --detach 31ec3af03ce17c3179488357e24adcf0b3db738e
python reference/rebuild.py /tmp/reflex-llm-asm
```

The rebuilder verifies the two included source files by SHA-256. The adapter verifies its 8,174-byte image at import. `assemble_measured` measures guest setup and the complete guest assembly call separately. The latter includes parsing, direct instruction emission and label fixups under emulation.

## Whole-kernel check

The optional independent check boots the published ELF with 128 MiB of guest RAM and one virtual CPU per run. It submits unmodified source to the kernel's serial `eval160` command, then compares the first and last 24-bit pixel hashes, frame count and exit flag with the Reflex binary on the same input tape. The kernel retains its APIC deadline. Host timeouts bound boot, input and response. On this ARM64 Mac both CPU paths use emulation. The guest-reported `ms` and host serial round-trip use different clocks.

```bash
curl -fL https://huggingface.co/alesha-pro/I-Deleted-Linux-ZeroApp-2B/resolve/e3dd18c9f97bda59264b8b9010fb4e5d3d2e6ede/os/zero-app-os.elf -o /tmp/reflex-zero-app-os.elf
cargo build --release --locked
python baseline/qemu_eval.py --elf /tmp/reflex-zero-app-os.elf --out results/qemu_golden.json
python baseline/qemu_eval.py --elf /tmp/reflex-zero-app-os.elf --generations results/generations --out results/qemu_generated.json
```

The runner checks the ELF digest and requires `qemu-system-x86_64` on PATH. The default `--accelerator tcg` works on ARM64. For Linux with working x86 KVM, `--accelerator kvm` selects hardware virtualization. Each tape starts a fresh diskless, networkless guest. No weights are needed for evaluating saved source. QEMU data belongs to Pipeline A. Pipeline B needs only the validated binary stream, the Rust encoder and the emulator.
