# Binary Ring-3 frame backend

A saved `.rabi` file is the only program input. The Rust encoder validates and links it in a temporary directory. QEMU loads the resulting bytes and a bounded input tape into supervisor-only guest RAM. The 16,728-byte trusted guest contains the upstream boot code, drivers and Ring-3 sandbox plus `frame_guest.asm`. It boots once per tape and runs up to 256 frames without host callbacks between instructions. The guest links no text assembler, shell, tokenizer or inference engine.

```sh
cargo build --release --locked
python reference/guest/run.py artifacts/arkanoid/program.rabi --keys 0202100400010802
python reference/guest/verify.py --out results/qemu_binary_guest.json
```

On Linux with an accessible x86 KVM device, add `--accelerator kvm` to select `-accel kvm -cpu host`. On this Mac the tests used QEMU 11.1.1 TCG. KVM execution speed has not been measured. The standard-library launcher requires the packaged trusted ELF and `qemu-system-x86_64`. It starts the VM without network interfaces, drives or a monitor. Each guest has one virtual CPU and 128 MiB of RAM.

The binary input has magic `RVM0`, little-endian u32 code and tape lengths, 256 bytes of input bits (zero-padded), and 1–65,536 linked instruction bytes. The guest maps user code RX, the arena/stack/framebuffer RW+NX and the ABI page read-only. Whole pages outside the 64 KiB arena and the code range are absent. The final code page's unused bytes contain breakpoint traps. Hardware permissions apply at page granularity; the final framebuffer page has padding. The sandbox disables legacy full-size VGA mappings. A 100 ms guest APIC watchdog bounds each frame, with an independent host wall-clock deadline. Guest inputs cannot select host resources.

The guest reports `RBGO` once setup finishes, then five little-endian u64 words per frame (upstream stop reason, exception vector, RAX frame status, pixel-word FNV hash and calibrated guest nanoseconds). Reason 0 means the frame returned via the exit gate, 1 means fault and 2 means watchdog. RAX 0 presents another frame and RAX 1 finishes the application. The launcher stops after any other status or reason. Guest frame duration covers supervised entry, execution and return. The host round-trip includes all frames, pixel hashing and serial transmission after readiness. Timing in a TCG guest is not physical x86 CPU timing.

`verify.py` compares the binary runner against `qemu_golden.json`, which was independently recorded using the unmodified published ELF and assembly source. The eight-frame idle and active tapes for all five applications match on the first and final hashes, frame count and exit status. Intermediate binary-run hashes and timings remain in `results/qemu_binary_guest.json`. This runner is a batch execution backend. The transactional development terminal uses its separate Unicorn frame backend for inspecting and mutating state.

To rebuild the trusted image using NASM 2.16.03, LLD and llvm-objcopy, use the same pinned upstream checkout as the [reference assembler](../README.md).

```sh
python reference/guest/build.py /tmp/reflex-llm-asm --out /tmp/guest.elf
shasum -a 256 /tmp/guest.elf reference/guest/guest.elf
```

Upstream sources and their compiled objects retain the [MIT notice](../LICENSE.upstream).
