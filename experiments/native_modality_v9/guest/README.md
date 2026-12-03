# Protected 64-bit machine

The release ELF contains a Multiboot 1 header and a short 32-bit entry. The entry sets a 64-bit GDT, enables PAE, long mode, NX, SSE2 and supervisor write protection, and jumps to an x86-64 kernel. The loader-facing container is ELF32 because Multiboot 1 enters in protected 32-bit mode. Its payload is linked as ELF64 before wrapping, and actual user execution uses a 64-bit code segment and IRETQ. The boot checks a real 64-bit load from a supervisor alias at virtual address 0x100000000. Physical addresses for the model remain below 2 GiB in this build. The layering follows the same Multiboot-to-long-mode strategy as the upstream assembly project. [Inspected upstream boot source](https://github.com/alesha-pro/llm.asm/blob/2e5203d79786854dc5388ff23b22050958cd31f4/02-baremetal-os/boot.asm)

## Runtime ownership

- The trusted, supervisor-only regions include the trained constants (RO/NX), kernel text (RX), model working arrays (RW/NX), interrupt table, timer state, observation catalog and transaction validator. Generated code is limited to fixed field observations, finite native instructions, job-owned work and result cells. Both a user stack and a user data page are nonexecutable.
- The primary compiler composes active, model-selected scheduling blocks. The generic integer scorer lowers equality, signed comparisons, Boolean logic, conditional selection and numerical constants to x86-64. The user data pointer arrives in RDI. A verified program finishes with a fixed interrupt returning through the TSS-backed trusted stack. The fallback decision after an execution fault is ineligible, rank zero, no retry and no new timer. The guest has no UART machine-code upload command.
- The second compiler validates arbitrary learned row order in a 12-row finite predicate IR. FIELD, signed IMM, EQ, LE, LT, AND, OR and NOT operate on four numerical fields or checked backward typed references. The last row must be boolean. A valid compile seals a separate code page; verification failure retains the previous code. The predicate gets its own private numerical data page. During predicate evaluation the primary execution and data slots are supervisor-only. Model parameters, validation, page transitions and execution budgets remain trusted.
- A 1 kHz virtual PIT interrupt enforces a 50 ms TSC-based budget for a running CPL3 graph. The supervisor checks and handles due job timers between requests. A pending job keeps its original arrival timestamp across model revisions. UART and PIT IRQs may run during inference, but a long neural request can delay execution of a newly due job until the terminal loop regains control. Callback records report observed age and elapsed TSC counts. No hard real-time guarantee or hardware energy measure follows from this emulator.
- Each normal request may use one further model call after an inspection or validation error. First-pass feedback is zero, returned inspection feedback is one, and returned refusal feedback is the negative status. REJECT and completed INSPECT leave the policy unchanged. The model receives the graph revision and field values; a refusal alone cannot reveal an unexpressed user intention.

## Serial commands and observations

The guest reads up to 1,024 printable ASCII bytes per line; the transformer separately enforces a token quota. An overlong line is discarded as a whole. A plain line permits an inspection/refusal and at most one feedback-conditioned follow-up. `/one TEXT` explicitly requests one pass; `/interactive TEXT` permits both. `/predicate TEXT` asks the learned circuit head for a secondary executable predicate. `/check class resource age event` evaluates it. `/probe class resource age event` evaluates the installed primary policy independently of the live job. `/event` posts a fresh image-type job with resource reading 2, and `/reset` clears the two installed objects and pending job. `/inspect` reads the code/protection metrics and current policy. `/echo` toggles character echo. These diagnostic and UI commands do not infer request semantics.

Output lines contain integer observations:

| Line | Fields |
|---|---|
| READY | PIT-calibrated guest TSC ticks per millisecond |
| INFERENCE | Pass index, input feedback, inference status, expected revision, action row count, object count |
| OBJECT | Catalog index and the four typed input-object fields |
| ROW | Operation, target field, numerical operand handle |
| STATE | Revision, active field mask, preferred class, batch age, maximum age, resource cutoff and additional event |
| OBS | Transaction status, inspection flag, observed revision, active mask |
| FIELDS / ACTION | Class, resource value, age, event; eligibility, rank, retry, next requested absolute wake age |
| TIMING | Inference ticks, compiler ticks, ticks from inference start through validation/compile; the last interval also includes diagnostic UART output before publication |
| MODEL_PROFILE | Object extraction, tokenization, forward and head ticks; token count, forward-completed indicator, object count, row count |
| EVENT | Revision, callback number, observed age, four policy outputs, cumulative model calls, execution ticks, ticks since arming |
| PREDROW / PREDCOMMIT / PREDICATE | Fixed-width circuit row; status, installed predicate version and emitted row count; queried boolean result |
| MEMORY | Pointer width, model/scratch/text/generated code/user-data flags, last CPL, W+X page count, text/weights/scratch/linked-span/generated bytes, Multiboot low contiguous mem_upper KiB, UART drops and above-4-GiB mapping check |
| DONE | Status, current policy revision, cumulative inference calls |

Page flags use bits 1=present, 2=writable, 4=user, 8=NX. `/stage N` dumps a complete diagnostic tensor as numeric IEEE float bit patterns. Nothing from this readback enters guest inference. The seeded `/fixture 0..3` presets exist only in the separately compiled test image with `V9_LAB_FIXTURE`. The standalone release rejects them.

## Protection and compiler checks

`/test` runs fixed in-image diagnostic probes. CPL3 encountered #PF error codes **7,5,5,5,5,7,21** for an attempted model write, reads of supervisor scratch, kernel text, IDT and the private predicate object, write to the RX code slot, and attempted NX fetch. The guard refused W+X with TYPE, caught an invalid instruction at vector 6 and timed out a finite diagnostic loop. The original code bytes, permissions and behavior were restored and compared. The classifier, clock or user input cannot supply a diagnostic address or arbitrary test bytes.

`/check` without arguments exercised **all 32 combinations** of the five lifecycle blocks on seven events, three job classes, three pressure observations and six ages. All **12,096/12,096** actual CPL3 decisions agreed with a separately evaluated predicate. Thirteen real transaction checks covered signed cutoffs, minimum and maximum duration, stale revision, inactive/incorrect operand handles, cross-field copies, atomic failure of the second operation, explicit reject/inspect, and relative subtraction. A separately named mechanisms fixture additionally checked predicate edge/type/size rejection, persistence of an earlier valid predicate and simultaneous retention of the primary graph. The fixture refuses every human inference request and was excluded from model results.

From the repo root, after obtaining the release ELF:

```bash
python3 -S -m experiments.native_modality_v9.guest.verify \
  --image /tmp/reflex-v9.elf --out /tmp/reflex9-guard.json
```

## Firmware preparation and physical requirements

The direct QEMU image is linked at 1 MiB. The same 499,061,232-byte neural payload, including exactly the same 498,991,236-byte weights/codec region, is available in a second deployment variant linked at 16 MiB. The variant checks that one type-1 Multiboot/E820 RAM record covers the entire image, and refuses overlapping firmware-reserved records. Testing the ordinary 1 MiB layout on OVMF exposed ACPI NVS reservations from 8 to 9 MiB. The legacy `mem_upper` there was only 7 MiB even with 2 GiB of installed RAM. The first large image stopped at that check. The relocated image entered long mode from the same emulated firmware. Fixed addressing makes the target board's actual memory map a deployment prerequisite.

The firmware medium is a GPT disk file, with primary and backup GPT headers and a FAT32 EFI system partition. It carries a pinned BSD-licensed Limine v10.8.5 EFI loader and its license, a Multiboot menu entry and the firmware-layout kernel with weights embedded. The metadata and FAT volume ID permit a deterministic rebuild with mtools 4.0.50. We rebuilt the entire 534,773,760-byte disk twice and matched bytes. The kernel requests a graphics-capable Multiboot handoff because Limine on UEFI rejects text-mode Multiboot payloads. Runtime input/output remains on COM1. [Loader source and pinned binary](https://github.com/limine-bootloader/limine/tree/7a9013f305de0bea1f6310e76e7baba30499fef0) · [License](LICENSE-Limine.txt)

| Requirement | Measured or required configuration |
|---|---|
| CPU | One x86-64 core with PAE, NX, SSE2, SSSE3 and TSC. The quantized decoder uses SSSE3 packed dot products. The current ELF has no GPU/AVX requirement. |
| RAM | A 510,832,992-byte linked span including model, working arrays, page tables and stacks. Direct QEMU boot/inspection passed at 512, 768 and 1,024 MiB. Firmware must accommodate the 16 MiB base plus the complete span in **one usable range**, its own allocations and temporary loader buffers. **2 GiB** is the tested UEFI configuration and the recommended first physical target. |
| Boot path | x86-64 UEFI removable-media support and a graphics-capable firmware handoff for the pinned loader. The board's boot policy must already authorize the loader. No Secure Boot signing or board-specific boot approval was tested. |
| Storage | 534,773,760-byte disk file; a separate lab-owned boot medium of at least 1 GiB is sufficient for this artifact. Runtime requires no storage driver. The file expands to a disk; neither packaging nor the reproduction suite opens or writes a block device. |
| Console and clock | A documented PC-compatible 16550 UART at COM1/0x3f8, IRQ4, 115200 8N1; an independent terminal at board-appropriate voltage. Legacy 8259 PIC and 8254-compatible PIT channels 0 and 2. There is no guest USB keyboard/display driver. OVMF handles the emulated read-only boot USB. |
| Acceleration | Direct physical SSSE3 is the baseline. Separate CPUID-dispatched AVX2/VNNI kernels and multi-core prefill are future work requiring host-reference numerical checks. The measured TCG latency does not predict physical throughput. |

To reproduce packaging, install GNU mtools 4.0.50 (mformat, mmd, mcopy), QEMU x86 firmware and LLVM. `--loader-dir` caches the checksummed public EFI loader. Use a new ordinary output file. The physical packaging command deliberately provides no command for installation on a block device.

```bash
v=experiments/native_modality_v9
CLANG=/usr/bin/clang bash "$v/build.sh" /tmp/reflex9-fw-build firmware
python3 -S -m experiments.native_modality_v9.guest.firmware \
  --kernel /tmp/reflex9-fw-build/reflex-v9.elf \
  --out /tmp/reflex-v9-uefi.img --loader-dir /tmp/reflex9-limine
python3 -S -m experiments.native_modality_v9.guest.firmware_verify \
  --image /tmp/reflex-v9-uefi.img --firmware-dir /opt/homebrew/share/qemu \
  --prompt 'Set the batch floor to 23 ms.' --out /tmp/reflex9-uefi-run.json
```

A fresh OVMF process booted the read-only virtual USB without QEMU's direct `-kernel` loader. The guest reached serial inspection in 7.169 s and returned a fresh Qwen response at 13.488 s from process start. It saw the 23 ms input object, emitted `[1,1,1]`, committed revision 1 and returned a 23 ms wake target under ring 3. Physical hardware was not tested. Before attempting a physical boot, identify a separately authorized board, verify its E820 layout, UART header, CPU features, boot policy and PIC/PIT compatibility, and preserve its normal boot media. Capture serial output from the first lab boot and run the same inspection, protection and timer checks before interpreting throughput.

The released direct ELF used Homebrew Clang 23.1.5. The separately linked firmware ELF used Apple Clang 21.0.0 (clang-2100.1.1.101). Both used lld 23.1.5. A clean public checkout reproduced the 534,773,760-byte raw disk byte-for-byte with the original firmware compiler and mtools 4.0.50. A Homebrew Clang firmware rebuild has the same trained data but different executable bytes and image identity.
