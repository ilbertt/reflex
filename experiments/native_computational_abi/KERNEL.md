# Persistent frame kernel

The local kernel owns program identity and version, immutable linked code, the current ABI stream, arena, framebuffer, stack, frame counter, exit status, last observation and one undo snapshot. SQLite commits a whole operation or rolls it back. A write transaction serializes execution with modification across processes. Mutations compare the caller's expected version, so two clients stepping the same version cannot both advance the simulation.

## Running a session

Build the encoder with `cargo build --release` in this experiment and use the Python environment containing Unicorn 2.1.4. The following commands run independently of model inference.

```sh
python control_demo.py artifacts/flappy_bird/program.rabi --output results/control.json
python terminal.py /tmp/reflex-session.sqlite
```

In the terminal, the following sequence starts the saved Flappy Bird program, advances it, reads velocity, grants an edit through a four-byte writable range chosen at creation, then advances the game again. Saving a ticket lets the same user reopen this program from a later process. Ticket files contain a bearer capability.

```text
create artifacts/flappy_bird/program.rabi 8 4
step
read 1 8 4
write 8 80000000
step
read 1 8 4
block 5 /tmp/gravity.block
save /tmp/flappy.ticket
quit
```

`python terminal.py /tmp/reflex-session.sqlite` followed by `open /tmp/flappy.ticket` resumes the session. `pixels FILE` exports 160×120 little-endian XRGB8888. `validate HANDLE FILE` and `patch HANDLE FILE` take a complete binary block record. `rollback` restores the snapshot immediately preceding the most recent committed state or executable edit, including subsequent frame progress. The restored image gets a new revision. A second rollback requires another committed edit.

`control_demo.py` runs the state and executable patch sequence, verifies velocity and pixel hashes, and tests a well-formed replacement that faults during validation. Its block edit supplies only the replacement record. The linker resolves all displacements and regenerates the immutable machine image. The time recorded for a patch includes opening the store, relinking and a speculative isolated frame. Validation exercises one concrete state and a no-key input, so it cannot establish behavior for every future frame. Later frame faults also leave the last committed state intact.

## Binary control format

Integers are unsigned little-endian unless a data payload defines another type. `kernel.py DATABASE [PACKET]` accepts exactly one request from a file or stdin. It writes one binary result to stdout. `Kernel.dispatch(bytes)` implements the identical protocol for the terminal and local callers.

| Request header | Type |
|---|---|
| Magic | four ASCII magic bytes `RCTL` |
| Wire version, operation | u8, u8 |
| Program ID, bearer capability | u64, 16 opaque bytes |
| Expected version, payload length | u64, u32 |

| Operation | Opcode | Payload | Success body |
|---|---:|---|---|
| Create, allocate and link | 1 | five u32 values for arena bytes, first writable offset, writable extent, initial-data length and stream length. Follow with initial data at offset zero, then complete RABI stream | random 16-byte capability |
| Run one frame | 2 | u8 keys (0–31) | frame observation |
| Inspect last frame | 3 | empty | last committed observation, empty before first frame |
| Read | 4 | u16 region, u32 offset, u32 length | selected bytes |
| Write and commit data | 5 | u16 region, u32 offset, bytes | empty |
| Validate replacement block | 6 | u16 stable handle, whole block record | speculative observation |
| Validate and commit replacement block | 7 | same as 6 | speculative observation |
| Roll back last edit | 8 | empty | empty |
| Read a block | 9 | u16 stable handle | whole block record |

Create uses program/version zero and 16 zero capability bytes. Region 1 is the arena, region 2 the framebuffer. Only arena bytes in the original granted interval may be directly edited. Region 3 provides guest-readable ABI metadata. The capability authorizes frame execution, inspection and block replacement. Program IDs alone convey no authority. Reads accept expected version zero to discover the current revision. Writes, frames, validation and rollback require an exact revision. Committed frames, edits and rollbacks increment it by one. Creation starts at version one.

Replies start with `ROBS`, u8 wire version 1, u8 status, u64 program ID, u64 version and u32 payload length. Failures carry zero ID, revision and payload length. Status values are 0 success, 1 malformed/invalid, 2 denied, 3 stale revision, 4 quota, 5 frame fault, 6 ended, 7 no undo snapshot and 8 local service unavailable. The binary frame observation is u32 zero-based frame number, u8 keys, u8 frame status, eighteen u64 registers in `frame.REG_NAMES` order, and two 32-byte SHA-256 digests of the arena and framebuffer. It describes the last completed frame independent of subsequent data edits. Explicit reads always see current data.

## Guest execution and limits

The runner constructs a fresh x86-64 Unicorn CPU per frame and copies only committed guest state into explicit mappings. Guest register assignment follows upstream `sandbox_run_frame160`. R12D carries floor(frame × 1000 / 60) milliseconds modulo 2³², R13D carries left/right/up/down/action in bits 0–4, R14 is stride 640, R15 is the framebuffer, and other GPRs start zero except RSP. Initial RFLAGS is 0x202. The saved return address is the exact frame trampoline. INT 0x80 or arrival at that trampoline accepts RAX 0 (present) or 1 (end). Direct return reports the trampoline address in RIP. The test runner accepts arbitrary ticks for deterministic tapes.

| Guest object | Base | Limit | Permissions |
|---|---:|---:|---|
| Frame ABI metadata | 0x10000000 | 4 KiB | R |
| Code | 0x10010000 | 64 KiB | RX |
| Arena | 0x10100000 | 1–65,536 bytes | RW |
| Stack | 0x10300000 | 64 KiB | RW |
| 160×120 framebuffer | 0x20400000 | 76,800 bytes | RW |

Unmapped pages, page protections and sub-page boundary checks cover invalid access. The frame ABI page describes the 160-mode framebuffer, stride, synthetic time and dimensions. Upstream's legacy full-size framebuffer ABI page, asynchronous timer, live PS/2 devices, privileged code and model-driven fault repair lie outside this frame contract. The framebuffer, stack and arena persist across successful frames. The stack return slot resets at each invocation. INT 0x80 is a frame gate only. No host files, sockets or syscall services are mapped into the guest.

Each frame has a maximum 16 million instructions, a two-second emulation timeout and a 16 MiB translation cache. The persistent kernel runs the emulator in a fresh user process with a five-second parent wall timeout, three CPU seconds, no core files and zero regular-file output limit. Linux also caps the worker's virtual address space at 1.5 GiB. A Linux parent running as root drops supplementary groups and switches the worker to UID/GID 65534 before reading the guest. These are software emulation and process resource controls. The local database and terminal assume a trusted OS account, and the emulator and its Python bindings are part of the trusted computing base. This experiment provides no network listener, multi-user OS sandbox or guest-native timing. In-process `frame.run_frame` supports differential tests and benchmarks without the persistent worker's spawn and SQLite overhead.

At most 32 programs and one undo snapshot per program can reside in a store. The stream and generated code each have independent size checks. The store caps SQLite at 16,384 pages (64 MiB with the default 4 KiB page size). Program creation zero-fills the arena after initial data. Fresh worker memory and immutable image replacement ensure a code page is never writable to a running guest.

## Backend availability and overhead

The local ARM64 Mac's `qemu-system-x86_64 -accel help` advertised only `tcg`. The experiment's x86-64 RunPod with an RTX PRO 4500 Blackwell reported `ls: cannot access '/dev/kvm': No such file or directory`. The pinned upstream OS therefore lacks its normal KVM acceleration on both tested machines. This experiment uses software CPU emulation for the executable images. Native x86-64 application throughput remains unmeasured.

The control demo reruns the identical first Flappy Bird frame five times per mode. It starts a fresh program snapshot in each trial, rotates the mode order, and checks register, state and framebuffer equality. In-process measurements include constructing and initializing Unicorn. Worker measurements add process startup, resource limits and binary copy-in/copy-out. Durable step measurements include the transaction, capability check, guest execution and committed observations. `results/control.json` records raw timings, medians, the database size and process peak resident memory. Child peak RSS is the largest child measured by the driver, including encoder and emulator processes. It cannot be added to the driver's peak as a simultaneous memory measurement.
