# Reflex guest for QEMU

The image is a freestanding Multiboot v1 ELF loaded by the QEMU PC machine. It uses 32-bit protected mode on an emulated x86-64 CPU with PAE and NX. This choice lets the multiboot loader enter the guest directly and supports the Reflex ABI's signed 32-bit words. One vCPU runs a fixed validator and native emitter at CPL0. The installed model graph runs as straight-line x86 instructions at CPL3. One COM1 UART connects a host controller. The guest has no filesystem, network, process scheduler, dynamic allocator or inference engine.

## Build and exercise the binary interface

From the repository root, with Python 3.10+, Clang, LLVM lld and QEMU on PATH:

```bash
python3 -m experiments.native_modality_v7.guest.verify \
  --out-dir /tmp/reflex-v7-guest --output /tmp/reflex-v7-guest/observations.json
```

This command builds twice, compares the ELF bytes, boots the image, and tests both ABI modes. It checks all ten score operations, signed saturation, stale revisions, a poisoned draft, node limits, invalid messages, hardware protection, cancellation and three hardware timer deliveries across two boots. Its hand-constructed ABI fixtures exercise mechanisms. Fresh neural generation uses the separate host-side demonstration described in the experiment README.

To test a restored image directly, add `--image /path/to/reflex-v7.elf`. Set `CLANG`, `LD_LLD` or `QEMU` to choose another executable. The equivalent boot command, with the binary protocol on standard input and standard output, is:

```bash
qemu-system-x86_64 -machine pc -accel tcg -cpu max -smp 1 -m 16M \
  -kernel /tmp/reflex-v7-guest/reflex-v7.elf -nic none -no-reboot \
  -nodefaults -display none -monitor none -serial stdio
```

The Python `Guest` controller starts this command, reads the boot handshake and closes QEMU on exit. A terminal is unsuitable for interactive use of the binary UART. Booting an ELF here relies on QEMU's firmware and Multiboot loader. Physical-machine boot, a persistent volume, guest inference, and real hardware energy measurements have not been tested.

## Transport

Every message contains 32 signed little-endian 32-bit words (128 bytes). Word 0 is magic `0x37584652`, word 1 is the transport operation, word 2 is the request sequence, and word 3 is the number of payload words (0–28). The remaining words hold the payload followed by zero padding. Controllers allow one outstanding synchronous request and queue interleaved timer notifications. Use an ordered, reliable byte stream. Restart the guest on loss of frame alignment. The local serial endpoint is the device capability.

| Transport ID | Numeric payload | Reply |
| --- | --- | --- |
| 1 STEP | One Reflex action packet | Existing ABI status and observation. |
| 2 DECIDE | All 9 v6 or 11 v7 integer fields | Status then the three or four installed graph results. |
| 3 ARM | v6 only, duration 1–60,000 ms and 9 fields | Status. On success the request sequence is the timer handle. |
| 4 CANCEL | Current timer handle | Status, including stale for a different handle. |
| 5 INSPECT | Empty | Paging, CR0.WP, PAE, EFER.NXE, four page-flag observations, last execution CPL, counters and footprint. Field names are in the Python controller. |
| 6 PROBE | Empty | Three hardware page-fault error codes from fixed conformance checks. |
| 7 HELLO | Guest-initiated at boot | Transport version 1 and signed word width 32. |
| 8 TIMER_RESULT | Guest-initiated, echoes original handle | Counter, registered delay ms, current revision, decisions, v7 updated age if applicable, and idle-HLT count. |
| 9 OPEN_V7 | Empty, on a fresh device | Status. Selects v7 for the lifetime of the guest. The default is v6. |
| 10 OBSERVE | v7 only, all 11 fields | Status, four decisions, newly armed handle or 0. |

An invalid header length or operation returns MALFORMED (1). The six v6 statuses retain their IDs. An unsuccessful edit leaves the previous installed object active. ABORT clears a poisoned draft. COMMIT increments its revision and seals the generated code. Both modes support the v6 BEGIN, ADD, SAVE, BIND, COMMIT, DISCOVER and ABORT operations and all ten v6 node types. DISCOVER returns event handles 101–107. The payload descriptors follow each mode's own catalog. A v7 SAVE takes four typed return-node indices (boolean, integer, boolean, integer). New integer fields 10 and 11 denote other interactive demand and job cost. Unbound events return false, zero, false and, in v7, minus one.

The v7 OBSERVE operation supplies a job's queue age in field 7. A deferred graph result can request an absolute wake age. The trusted mechanism subtracts the current nonnegative age, rejects expired values and delays above 60 seconds, and programs a one-shot PIT timer. Minus one requests no timer. A second outstanding timer returns STALE. IRQ0 wakes the idle guest and evaluates the currently installed graph with event 2 and the job age advanced by the programmed interval. One hardware callback yields one notification and returns the guest to its idle loop. The guest supplies no policy-specific delay or priority. The initial age and other job fields are controller observations. The advanced age is the elapsed programmed PIT interval in the virtual machine. Host elapsed time includes transport and emulation jitter. A full multi-job worker pool, independent ongoing resource sampling and recurrent self-arming are outside this guest.

## Execution and protection

The validator checks packet shape, operand index, type, 32-node quota, event capabilities and transaction revision. CONST and FIELD operands lower to immediate values and fixed slots. The remaining operators access validated predecessor slots. There are no indirect jumps, program-supplied addresses, I/O opcodes or native machine-code upload command. `int 0x80` terminates a graph and returns to a fixed TSS-backed kernel stack. The boot code and compiler are trusted components.

Only linked guest pages are mapped. Kernel text is supervisor RX and kernel data supervisor RW/NX. The generated page transitions from supervisor RW/NX during installation to user RX before execution. User scratch and stack are RW/NX. The interrupt table, TSS and page tables remain supervisor-only. Supervisor write protection is enabled. No alternate writable alias is mapped. A controlled conformance command attempts exactly three accesses to dedicated validation pages from CPL3. QEMU delivered page faults 7 (write to read-only), 5 (read from supervisor-only), and 21 (instruction fetch on NX). The handler checked CR2 and saved CS, then restored the installed generated object. Tests assert zero writable-executable mapped pages and the expected decisions following the probes. These tests exercise the listed properties. They do not prove the absence of implementation defects.

The 8254 PIT on IRQ0 implements one-shot timeouts in slices up to 50 ms, using the PIC and a latched status check for stale interrupts. UART RX interrupts and IRQ0 wake the same `sti; hlt; cli` idle loop. HLT counts include serial interrupts during transmission of diagnostic requests. Use the paired host experiments for workload efficiency measurements. The guest preserves the installed object and revision across UART operations and edits, within one boot.

## Measured footprint

The reference build used Homebrew Clang and lld 23.1.5, QEMU 11.1.1 and TCG on the Mac. The ELF is 18,992 bytes, including symbol and section tables. Its SHA-256 is `f4bcbacfeb4a9114b89ef526e2ca91463172c1e0f29d40a6c92e4027bba1f6c2`. Two independent build-output directories produced identical bytes. Compiler versions can change the binary. Use the release checksum for exact restoration and the functional suite for another toolchain.

The linked span is 90,112 bytes including alignment, stacks, the 4 KiB executable slot, 4 KiB per scratch/staging page and page tables. The text section is 5,297 bytes including the 12-byte Multiboot header, with another 168 bytes of read-only constants and 54 bytes of initialized writable data. A writable ELF segment includes additional zero-filled runtime state; section and segment totals describe different views of the same memory. The reference v6 all-operator fixture emitted 227 bytes; the subsequent fixture emitted 64. Each active graph is capped at one 4 KiB page. The virtual machine is configured with 16 MiB RAM. Firmware, QEMU, the host OS, Python/PyTorch, adapters and host model weights are external to these guest sizes. The QEMU monitor's `info roms` reported a 262,144-byte BIOS plus the 9,216-byte kvmvapic and 1,024-byte multiboot_dma option ROMs. It also listed ACPI firmware configuration tables and the ELF load segments. These are separate from the guest program's compiled text.
