# Protected numerical workspace

The guest boots a single x86-64 CPU into long mode through the v9 Multiboot entry. A printable ASCII line reaches a resident native constructor; its output is at most 16 numeric SSA rows. The trusted kernel type-checks and lowers these rows into x86-64 machine code. A special fixture build contains fixed programs for testing hardware mechanisms. It is never a source of live application-generation results.

## Execution contract

Four slots initially have revision zero, zero-valued LAST, and no executable. `/use 0` through `/use 3` choose a slot. A plain human request asks the configured neural route to create or replace its executable. On successful commit the revision increments and LAST is preserved. A validation or generation refusal leaves source rows, executable, revision, LAST and cache unchanged. All state persists for the current boot. `/reset` deliberately clears the four objects and timer.

Each instruction is four signed integers, opcode and three operand cells. Unused cells must be zero. X=1, Y=2, ACC=3, LAST=4 and IMM=5 produce signed integers. ADD=6, SUB=7 and MUL=8 take two earlier integer nodes. LT=9 and EQ=10 take two integers and return a Boolean. SELECT=11 takes a Boolean and two earlier values of equal type. CALL=12 names a previously installed slot and two earlier integer argument nodes. References are zero-based. The final row must have integer type. The verifier rejects forward, stale, out-of-range and incompatible references. The only possible jumps are bounded compiler-owned control transfers. There is no serial interface to upload CPU instructions or memory addresses.

- `/run X Y` enters the protected generated object with the supplied values and ACC=0. A successful result becomes that slot's LAST.
- `/fold X1 X2 ...` submits up to 64 values in order. Each invocation sees X equal to the current element, Y=0, ACC equal to the previous invocation's result starting at zero, and LAST equal to the slot's committed value at the start of the entire operation. The fold commits only its final successful result. All three arithmetic operations check signed 32-bit overflow as the graph executes, including intermediate nodes.
- A CALL is compiled by bounded inlining at the caller's commit. Its arguments supply the called object's X and Y. The callee sees its own committed LAST and ACC=0. Its persistent state cannot be modified by the call. The caller pins the referenced object's revision. Replacing the callee makes a subsequent caller invocation return STALE. Self-calls, nested calls and expansions exceeding 64 internal values are refused.
- `/after M X Y` requests one delayed invocation at 1–60,000 ms on the current slot and revision. It uses the PIT-backed idle event loop; changing the targeted slot before delivery yields a stale-event receipt. Other slots remain usable. A long synchronous inference may delay the supervisor's handling of an already due event.
- `/inspect` shows workspace contents and actual page permissions (readable mask=1, writable=2, user=4, NX=8). `/test` runs fixed hardware conformance cases, restoring the live objects. `/echo` toggles UART input echo. Ordinary `/run`, `/fold` and timer invocations perform no neural forward pass.

The arithmetic compiler writes only to a supervisor-private staging buffer; it validates the whole graph and pins dependencies before sealing new code. Each object's program, compiled bytes and last value reside in supervisor-only storage. One active user RX page holds a copy of the object currently executing. A private user data slot contains numerical inputs, intermediates and outputs. The supervisor clears this slot and the user stack before each top-level invocation. The kernel exposes another object's LAST to a caller only through its validated CALL. In-flight neural dry-run proposals can be type-checked or executed with supplied numerical observations under the same bounded CPL3 checks; the published executable and all persistent values are restored. An exact-cache hit requires identical prompt bytes in the selected slot, a previously successful execution of the current revision, and current dependency pins. No test oracle or held language is consulted by the live cache. The hit itself retains the revision and the last computed value. The cache is a reuse convention for an existing object; a successful execution establishes arithmetic completion on those inputs, not user-intended semantics for every use.

## Serial records

| Record | Numeric fields |
|---|---|
| STATE | Slot ID, revision, committed LAST, program length, compiled byte count |
| INFERENCE | Bounded attempt index, available observation/refusal, constructor status, proposed row count |
| ROUTE | 0 executable memory, 1 compact controller, 2 foundation, 3 bounded feedback |
| ROW | Actual model output opcode and operands |
| INSTALL | Validation or generation status, target slot, resulting revision |
| PROFILE | Bridge-provided compact encode, compact decode, Qwen tokenize, Qwen prefill, Qwen decode, routing ticks, token count and foundation forwards |
| TIMING | Per-attempt request inference and independent validator/compiler/commit ticks. Diagnostic UART traffic between these intervals is excluded. |
| RESULT / EVENT | Status, slot, revision, result, input count, fold flag and cumulative foundation forwards |
| EXEC | Runtime control and actual CPL3 execution ticks for the result, separated from result printing |
| DONE | Status, current slot, revision, request count, foundation forwards, cache hits, successful element executions |
| STORAGE | Slot capacity, occupied slots, stored SSA rows, generated code bytes, cached-key characters, reserved object bytes, compiler staging-object bytes, fixed test-backup bytes |
| PAGES | Private mapped pages, user-accessible pages, W+X page count, whole weight-section check, whole scratch-section check, Qwen/compact encoder/compact readout/private neighboring object flags |

Status 0 succeeds; codes 1 to 5 are malformed, stale, type, handle and quota. Code 6 is checked arithmetic overflow; code 7 records a request for clarification or refuses an unresolved generation. The router may provide more specific observations in its own receipts.

## Conformance tests and physical boundary

From a clean checkout, build with Clang (x86-64 freestanding target), LLVM lld and llvm-objcopy. The standalone model build supplies its model sources and pinned weight assets through the top-level v10 build. The independent mechanism-only build is small and boots without models:

```bash
pkg=experiments.native_modality_v10.machine
python3 -S -m "$pkg.build" --fixture --out-dir /tmp/reflex10-mechanism
python3 -S -m "$pkg.verify" --fixture --image /tmp/reflex10-mechanism/reflex-v10-mechanism.elf --out /tmp/reflex10-check.json
python3 -S -m "$pkg.property" --image /tmp/reflex10-mechanism/reflex-v10-mechanism.elf --out /tmp/reflex10-property.json
```

The conformance-only generator exercised 32 deterministic mixed SSA graphs on 512 random and boundary inputs against an independent unbounded integer interpreter with explicit intermediate overflow checks. All 512 execution/status/state comparisons matched, including 120 retained-state overflows. The general hardware suite diagnoses real read/write/fetch protection faults, rejects a forbidden W+X transition, recovers from an intentional invalid instruction and preempts a finite over-budget computation. The workspace-specific probes target the **actual** linked Qwen parameter symbol, v8 frozen encoder parameters, compact head, and another slot's private object. The three model symbols produced CPL3 write-denial error 7; private object reads produced error 5. The fixture initializes its own model-shaped marker regions; test the final production image separately to exercise its production addresses. All probes target only fixed built-in conformance locations. There is no user-selected fault address.

The physical deployment candidate uses a GPT/FAT32 EFI System Partition in an ordinary file and a pinned Limine loader. OVMF boots it as read-only virtual USB; no QEMU direct kernel option participates. Use a disposable firmware-variable file. For a first lab trial, identify and authorize a board with x86-64 long mode, PAE/NX, SSE2 and SSSE3, a stable TSC, legacy 8259 PIC and 8254 PIT support, and a 16550-compatible COM1 UART at 0x3f8/IRQ4. Run serial at 115200 baud, 8N1 with board-correct electrical levels. UEFI removable-media boot and a graphics-capable firmware handoff are required by the pinned loader; the running guest uses UART and has no separate USB keyboard or display driver. The firmware ELF requires one contiguous E820-usable region starting at 16 MiB covering the entire linked extent, plus bootloader/firmware workspace. **2 GiB** is the reference firmware configuration; use a separate removable medium of **at least 1 GiB**. A board-specific RAM map can prevent boot at a fixed load address even with enough total RAM. A signed/Secure Boot path, ACPI/APIC-only timing, USB-only runtime input, and native silicon watchdog timing remain untested.

Use the provisioned read-only firmware image in emulation first, and compare the model-region checksum with the direct ELF. Inventory the board's UEFI policy, above memory range, UART and interrupt devices before proposing any physical test. For a separately authorized board, first capture the READY, MEMORY, PAGES and fixed protection receipts at the bench; then compare one short model output and a checked numerical run. Keep the existing system disk detached or unselected. The v10 packager writes only new regular files. It does not open a block device or alter NVRAM on the host. A Linux bare-metal CPU timing sample does not boot this UEFI image and cannot establish a board's compatibility.

```bash
pkg=experiments.native_modality_v10.machine
python3 -S -m "$pkg.firmware" --kernel /tmp/reflex10-fw/reflex-v10.elf \
  --out /tmp/reflex-v10-uefi.img --loader-dir /tmp/reflex10-limine
python3 -S -m "$pkg.firmware_verify" --image /tmp/reflex-v10-uefi.img \
  --firmware-dir /opt/homebrew/share/qemu --prompt 'Add x and y.' \
  --x 6 --y 9 --expected 15 --out /tmp/reflex10-uefi-run.json
```

Mode 5 adds learned semantic reuse of the current successfully executed object. A proposed executable route must supply rows identical to that live program and pass dependency checks. Only then can it retain the revision. Mode 6 accepts up to three explicit user-supplied numerical examples via `/example X Y ACC LAST EXPECTED`. The bridge may probe candidate programs using the nonmutating CPL3 trial primitive. Examples stay scoped to the currently selected slot, clear on switching slots or resetting, and can be removed with `/examples-clear`. Their presence in a separate feedback experiment constitutes extra information.

Mode 7 selects the secondary linked-function generator for an experiment on combinations of existing objects. It uses exactly the same numerical instruction validator and checked execution path.

The parameterized routine benchmark compares the same checked `x+y` computation and identical numerical inputs across three rotating boots of each arm. The Qwen and hierarchical arms install from the ordinary raw request. The conformance-only image obtains the graph from its fixed add fixture, modelling a preselected parameterized routine. Its synthetic profiling marker has no model or inference cost. After installation, every arm executes its installed object at CPL3 for each of the 64 numerical input pairs. The evidence reports compilation/selection/serial costs separately from invocation and exact-match reuse. A deliberately fast deterministic fixture receives no credit for interpreting a human request.

## Measured v10 images

Both ELF layouts were built using Homebrew Clang 23.1.5 and LLVM lld 23.1.5. The standalone ELF is 508,060,160 bytes with SHA-256 `deaa8e32c4472db4a3cdb146f4efce3e7ca0823bfd53c2fbf8c814c18799d8d8`. Its trusted text occupies 61,126 bytes, the trained parameter region 507,985,804 bytes, and inference scratch 7,525,296 bytes. The entire linked span including code, data, page tables, stacks and alignment is 520,188,256 bytes. Persistent slots reserve 21,664 bytes in total, compiler staging uses 5,416 bytes and the built-in conformance snapshot reserves a separate 21,664 bytes. Generated active code occupies one of the previously counted pages. These are overlapping measurements.

The tested firmware ELF SHA-256 is `5c8beb52fbdd50ee995963ad5f6d906df45f514f464fd46e6a127c9d8f8f4d67`. Its model region matched the entire direct-image model region with SHA-256 `3a59c5069b3d4c5afdd44e7cb0f75de81f63901ebfa9139f61c8e72e1675f2a3`. With mtools 4.0.50 and the pinned Limine loader, two independently created 544,210,944-byte raw disks matched SHA-256 `24eae59a2e4b68033a46cf2a8720a9d9165108c0c4684a731b35cf20b1380d29`. The 448,813,641-byte Zstandard download has SHA-256 `d0818025f486c9a7d7cad45d79cd737d0c2847d9322d721d975981b35485a641`.

On the reference Mac, OVMF booted the read-only virtual USB and reached the v10 UART at 7.179 seconds. The resident Qwen constructor received “Add x and y.” It compiled the resulting three-row numerical object; user inputs 6 and 9 produced result 15 at 10.505 seconds from launch. All 236 workspace checks passed on the actual model-bearing ELF. The hardware probe denied writes to the actual foundation weights, compact encoder and compact readout, plus a read from another slot's state. The live page audit found zero W+X pages.

Final RAM grid: direct loading reached READY and successfully answered inspection at 512, 768, 1,024 and 2,048 MiB. On the full UEFI medium, 512, 768, 1,024, 1,280 and 1,536 MiB reached the firmware boot-device startup message but did not reach guest READY within 25 seconds. The 1,792 and 2,048 MiB firmware trials both reached the terminal and passed page inspection. The lowest tested successful UEFI size is 1,792 MiB. This is a measurement of one emulated firmware path and cannot establish a physical minimum.

```bash
python3 -S -m experiments.native_modality_v10.machine.ram \
  --image /tmp/reflex10-direct/reflex-v10.elf --medium /tmp/reflex-v10-uefi.img \
  --firmware-dir /opt/homebrew/share/qemu --out /tmp/reflex10-ram.json
```
