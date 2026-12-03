# Standalone serial machine

The reference build links the compact constructor, graph-aware editor and exported v7 tensors into one Multiboot ELF. A single QEMU PC boots the image in 32-bit protected mode. Boot enables SSE2 floating point, PAE paging, NX, supervisor write protection, a TSS and a protected user-code entry. There is no guest kernel dependency, block device, filesystem, network device or inference server. The first request arrives as raw human text on the 16550 UART.

## Boot and use the terminal

From the repository root, after restoring the v7 evidence, export and build into an empty directory. The export step requires the documented neural dependencies. Direct terminal use only needs QEMU and the completed ELF.

```bash
pkg=experiments.native_modality_v8
python -m "$pkg.neural.export" \
  --v7 experiments/native_modality_v7/.runs/evidence --out /tmp/reflex8/params
python -m "$pkg.machine.build" --weights /tmp/reflex8/params --out-dir /tmp/reflex8/boot
qemu-system-i386 -machine pc -accel tcg -cpu max -smp 1 -m 256M \
  -kernel /tmp/reflex8/boot/reflex-v8.elf -nic none -nodefaults -display none \
  -monitor none -no-reboot -serial stdio
```

Type `/echo` once for character echo on an interactive serial console. Type the following lines, waiting for the first EVENT before entering the second request. Send an interrupt to the QEMU process from another terminal to quit.

```text
Run interactive jobs immediately and first. Batch remaining jobs for at least 20 ms when interactive work is idle. Override every delay at a maximum age of 80 ms. Wake on arrivals, timers, completions, resource changes and worker failure.
Set the maximum wait to 73 ms.
```

A plain request installs a graph on the first revision. On later revisions, a plain request invokes the editor on the current graph. This explicit session convention selects the model. The selected model determines its numerical output. `/new TEXT` explicitly requests a full replacement. `/event` posts a fresh image-work arrival to the current policy. `/inspect` shows the page-map and execution counters. `/test` runs fixed hardware and validator checks. `/preview0 TEXT`, `/preview1 TEXT` and `/peek TEXT` run diagnostic predictions without changing the execution object. `/stage N` dumps a complete diagnostic activation as decimal IEEE-754 bit patterns for numerical comparison. A transformer-enabled image also accepts `/transform TEXT` for the optional edit experiment. Input is bounded printable ASCII, at most 1,024 bytes.

## Execution and state

The guest reads a line, builds model inputs, evaluates the trained parameters and emits arrays of signed numerical packet words. Its constructor supplies BEGIN/ADD/SAVE/BIND/COMMIT commands. An edit supplies a revision and node handles with replacement constants. The controller reads the resident committed graph, checks all edit operations and passes a full numerical transaction through the v7 verifier. It commits only after validating the complete graph. The guest compiler emits straight-line x86 instructions into a protected code slot, changes its permissions to RX and enters CPL3. Printing packet IDs or diagnostics only serializes observations after the numerical installation path. The terminal has no command to upload machine code, input embeddings or a precomputed policy.

Every accepted request delivers the same synthetic arrival fixture, class 2 with one other interactive job pending. The neural policy chooses its eligibility, rank, retry and absolute next-wake age in milliseconds. If a valid delay is requested, the guest arms the 8254 PIT on IRQ0 and halts while idle. The timer generates its event observation and reevaluates the installed graph without another neural call. An edit while a job is still pending retains its start time, measures its current age using the calibrated timestamp counter, cancels the old registration and evaluates the new revision. A job that has already become eligible completes the fixture and the next request can create another. Revisions, timer counts and inference counts stay live through edits and refused requests. State is volatile across reboot. The fixture evaluates eligibility and contains no physical worker pool.

## Observations

| Output line | Fields |
|---|---|
| REFLEX8 READY | Virtual TSC ticks per millisecond, calibrated with a 20 ms channel-2 PIT sample |
| PACKET | Numeric constructor or editor words |
| INFERENCE | Neural return status; a partial result from an unsuccessful prediction cannot publish |
| TIMING | Encode, neural readout, numerical decode including pointer binding, install/compile, and total through publication in virtual TSC ticks. The optional transformer reports its complete model run in the total. |
| FIELDS | Eleven numerical observation fields as in v7 |
| ACTION | Eligible, rank, retry, next wake age |
| EXEC | Virtual TSC ticks spent in the candidate decision including privilege transition |
| DONE | Status, current revision and cumulative neural calls |
| EVENT | Revision, cumulative IRQ deliveries, job age, four policy outputs, cumulative neural calls, execution ticks and measured arm-to-response ticks |
| MEMORY | Weight, inference scratch, trusted text, generated code and user-data page flags. Next are last observed ring, W+X page count, trusted text bytes, model-section bytes, inference BSS bytes, linked span, active generated bytes, successful native executions, timer deliveries and halt count. Flags 1/2/4/8 correspond to present/write/user/NX. |
| STAGE | Stage number, scalar count and binary32 elements encoded as unsigned integers |

Network computation and term encoding run synchronously in the supervisor. UART transmit time for verbose diagnostics is excluded from the named internal stage counters. The trusted event loop masks interrupts during inference and diagnostic printing. It arbitrates pending UART and PIT work between requests. The job fixture advances PIT callback age by its programmed interval; total measured arm-to-response ticks and independent host wall time expose additional delay from interrupt delivery, emulation and serial transport. These timings describe QEMU TCG on the reference host. This prototype provides no physical real-time guarantee. Interleaved serial observations carry the live revision and inference count.

## Protection and recovery

Trusted text is supervisor RX. Parameter pages are supervisor RO/NX, private inference scratch and the input queue are supervisor RW/NX. Only a fixed generated-code page, numerical work page and one stack page are accessible at CPL3. The compiler stages code outside user space and briefly makes the execution slot supervisor RW/NX before publishing it user RX. Its transition routine accepts just those two states. A branch-free SSA program is bounded to 32 nodes with validated backward references. Device I/O and interrupt configuration remain trusted.

A 128 Hz RTC interrupt on IRQ8 independently checks a 50 ms virtual-TSC execution budget while CPL3 code runs. Deadline expiry, a user page fault or an invalid instruction returns control through the guest trap stack. A failed computation has a neutral decision; subsequent inference and valid publication remain possible. IRQ8 is masked outside CPL3 evaluation. The handler does not give the neural model an unbounded or privileged native-code interface.

Run this conformance suite using only the Python standard library and QEMU:

```bash
python3 -S -m experiments.native_modality_v8.machine.verify \
  --image /tmp/reflex8/boot/reflex-v8.elf --out /tmp/reflex8/isolated-run.json
```

The fixed probes attempt a user write to the real parameter region, reads of supervisor scratch and trusted text, execution from an NX stack, and a write to the active code slot. The CPU produced protection fault errors 7, 5, 5, 21 and 7. A forbidden W+X transition returned TYPE. A fixed finite diagnostic work loop was stopped by the RTC watchdog, and a fixed invalid-instruction diagnostic returned through vector 6. The test restores the original generated bytes and permissions. A separate 33-node transaction exhausted the verifier quota; a poisoned commit and stale revision were rejected. A live 5,000 ms deferral survived those checks. A human edit changed the bound to 573 ms on the same queued job. An oversized terminal line was refused and another event executed the retained revision. The test records the actual CPU and UART observations, application outputs and all human input.

The base test run occupied 8,376,320 bytes of linked address space from the 1 MiB load address, including 7,225,044 coefficient/codec bytes, 388,148 bytes of neural static workspace and 29,485 bytes of trusted text including the Multiboot header. Build and linker version affect these sizes. The linked span also includes alignment, kernel state, 128 KiB trusted stack, privilege and descriptor tables, page tables, static protocol state, the generated-code slot and user data/stack. QEMU is configured with 256 MiB physical RAM; guest-linked memory uses a fraction of that configured capacity. The current model and cached scheduling state live inside that image. Firmware/option ROMs, emulator and host OS are separate. See the ELF link map for exact object-level attribution.
