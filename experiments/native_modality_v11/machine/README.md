# Reflex v11 guest

The x86-64 kernel boots with four empty executable slots. The compact controller generates numerical SSA candidates from the request. The guest validates their operand bindings, runs them in a temporary CPL3 mapping, and asks for an expected numerical outcome. The currently installed application and its retained result remain available until a replacement is confirmed. A correction that contradicts a confirmed result immediately disables that executable.

## Using the UART

At `REFLEX11 READY`, type an ordinary request. Input is printable ASCII with a 1,024-character limit. The terminal prints candidates and their four-integer rows. A `QUESTION i X Y ACC LAST KIND NEXT` asks what value the computation should return. Interpret `KIND` as follows.

| Kind | Inputs to use |
|---|---|
| 0 | Run once on X and Y with the stated ACC and LAST. |
| 1 | Run again on NEXT and Y with the first result in ACC. LAST stays fixed. |
| 2 | Run again on NEXT and Y with the first result in LAST. ACC stays fixed. |

An overflow at either step is a typed outcome. Answer with `/answer 12`, for example, or `/answer overflow`. A successful answer may prompt another question. `READY i source rank nlabels` means the first surviving candidate agrees with the known examples and a bounded search found no remaining disagreement. Type `/confirm` to install. The global question limit per draft is three, including replacement questions after corrections. Explicit human constraints also have three storage positions. If you skip an issued question and supply other evidence instead, the issued question still counts against the budget.

| Command | Effect |
|---|---|
| `/inspect`, `/memory` | Read all slot states or the selected slot's confirmation, source, prior revision and constraints. |
| `/use 0` through `/use 3` | Select a slot. Switching slots abandons its pending draft. |
| `/constraint X Y ACC LAST KIND NEXT VALUE` | Supply an explicit typed observation to the draft or saved request. VALUE also accepts `overflow`. |
| `/correct i VALUE` | Correct an indexed observation, including after installation. Contradictory saved examples immediately invalidate the old computation. |
| `/run X Y`, `/fold X1 X2 ...` | Invoke a confirmed executable with one pair or up to 64 inputs. Fold starts at ACC=0, uses Y=0, and holds the original LAST fixed until completion. |
| `/after MS X Y` | Arm one timer for the selected slot. Delivery checks both the saved revision and confirmation. A successful event updates LAST. |
| `/replace REQUEST` | Open an edit with a fresh constraint set. This allows changing the task while keeping the prior executable and data until confirmation. Ordinary new requests on the same slot retain its saved constraints. |
| `/cancel`, `/unknown` | Abandon the draft. The latter records an explicit abstention. |
| `/rollback`, `/revoke` | Restore the previous compatible superseded executable or disable the active one. Rollback rechecks its examples and preserves the latest LAST. |
| `/review 1` or `/review 0` | Select optional independent confirmation for future drafts. At apparent consensus it asks one fixed extra question if the common three-answer budget permits. It emits `REVIEW_PROBE i` beside `QUESTION`. Boot and reset select the preregistered primary mode. |
| `/trace 1` | Emit every session search and evidence-filter trial, its numerical input, status/value and measured ticks. `/trace 0` disables the detailed stream. |
| `/test`, `/reset` | Run inherited protection and workspace conformance, or deliberately clear the in-memory workspace. |

`DONE` fields are status, selected slot, revision, request count, cumulative foundation forwards, confirmed reuse hits and committed element executions. The `GENERATE` receipt separately counts compact and foundation inference. `GEN_WORK` counts optional feedback trials and attempted graph edits inside the generator. `SEARCH` counts different probes, candidate evaluations, split pairs, live pairs and distinct outcomes. One sequence evaluation can require two CPL3 invocations. `GEN_TICKS`, `CUMULATIVE_TRIAL_TICKS`, `TOTAL` and `EXEC` are guest TSC ticks. The READY greeting calibrates ticks per millisecond.

A saved record has a request key, numerical program, model source and rank, up to three examples, physical slot revision, and direct callee pins. A call to an object that reads LAST also pins that object's state. Pure callees can keep receiving inputs without invalidating their dependents. `MEMORY_OBJECT` reports slot, status, physical revision, label count, source, rank, prior status, prior revision and current eligibility. Status 0 is absent, 1 generated, 2 example-tested, 3 user-confirmed, 4 invalidated and 5 superseded. `DRAFT` exposes the provisional status. Exact-text reuse requires current confirmation, compatible dependencies and successful replay of saved examples. These records persist across requests in guest RAM and clear on reset or power loss.

## Reproduce the sealed demonstration

The production and mechanism-only builds share the compiler, kernel and interaction state machine. Only the mechanism conformance build includes synthetic candidates. Set the build asset and tool paths documented in the parent experiment. The pinned release used Clang/LLVM 23.1.5, lld 23.1.5, mtools 4.0.50 and the Limine revision and SHA-256 checked in `firmware.py`.

```bash
v=experiments/native_modality_v11
pkg=experiments.native_modality_v11.machine
bash "$v/build.sh" /tmp/reflex11-direct
python3 -S -m "$pkg.verify" --image /tmp/reflex11-direct/reflex-v11.elf --out /tmp/production-check.json
python3 -S -m "$pkg.sealed" --image /tmp/reflex11-direct/reflex-v11.elf --out /tmp/sealed.json
python3 -S -m "$pkg.record" --transcript /tmp/sealed.json --out /tmp/standalone.cast
bash "$v/build.sh" /tmp/reflex11-fixture fixture
python3 -S -m "$pkg.verify" --fixture --image /tmp/reflex11-fixture/reflex-v11-mechanism.elf --out /tmp/fixture-check.json
```

The sealed driver reads the fixed sequence in `sealed.json`. Its host process sends prerecorded human inputs, waits for serial output and checks the expected receipts. The disconnected guest generates the executable rows afresh. The first two prompts use unfamiliar turnstile wording for elementary arithmetic. The third is a retrospective replay of successful held request 17.independent, selected after evaluation. The event-product graph was absent from both training and validation and appeared in two earlier evaluation records. Its first 16 hypotheses fail the numerical reply 145. The guest makes a fresh foundation forward, selects revision candidate 16 and installs it at revision 3. Two actual timer expiries update retained state from −14 to −2 and then −12. Repeating the request reuses the confirmed object. On the reference direct boot the complete 21-step dialogue took 14.45 seconds. Run `asciinema play /tmp/standalone.cast` to inspect the transcript.

A second fixed script, `review.json`, demonstrates the supplementary review mode on held case 02.independent. With the primary mode the single answer 4 had allowed a false installation. The guest now asks its extra question and receives 5. All initial candidates are inconsistent, so a foundation pass constructs a new candidate that returns the larger input. Run the same `sealed` driver with `--script experiments/native_modality_v11/machine/review.json` to reproduce this retrospectively selected example.

A third fixed script, `structural.json`, replays held case 09.lead, whose literal-normalized graph had zero matches in training, validation and earlier evaluation records. The request doubles the previous output and adds the new x. After two examples the guest installs a numerical subtree graft ranked 78 in the edit generator. Subsequent inputs 3, 4 and −1 yield retained outputs 3, 10 and 19. The final two inputs arrive via actual timer interrupts. This example was also selected retrospectively.

## Prepare a physical bench test

Build or restore the canonical UEFI medium. The regular-file builder creates a GPT with a FAT32 EFI System Partition. Its fixed boot path is `EFI/BOOT/BOOTX64.EFI` → Limine → the Multiboot1 kernel at 16 MiB. It generates both partition tables, checks the pinned loader, and refuses an existing output file.

```bash
v=experiments/native_modality_v11
pkg=experiments.native_modality_v11.machine
bash "$v/build.sh" /tmp/reflex11-fw firmware
python3 -S -m "$pkg.firmware" --kernel /tmp/reflex11-fw/reflex-v11.elf \
  --loader-dir /tmp/reflex11-limine --out /tmp/reflex11-uefi.img
python3 -S -m "$pkg.sealed" --image /tmp/reflex11-uefi.img \
  --firmware-dir /opt/homebrew/share/qemu --out /tmp/sealed-firmware.json
```

The emulation command attaches the image as a read-only removable USB drive and makes a disposable copy of the OVMF variable store. It uses no direct kernel loader or network device. Two new raw images compared byte for byte. The reference run reached READY in 7.31 s and completed the same 21-step dialogue in 20.64 s. The direct/firmware ELFs each contain the identical 507,985,804-byte model section. The linked span is 520,278,368 bytes including 7,572,688 bytes of neural scratch. `V11_STORAGE` reports 5,744 bytes each for active records and rollback records, 14,312 for the draft, and 8,576 for the incoming wave. These areas already count toward the linked span.

| Release object | Bytes | SHA-256 |
|---|---:|---|
| Direct neural ELF | 508072444 | `5042f95c6d98453d291a853d7672f9123cba3d63e9a6262ecaa5bcb9ed47067c` |
| Firmware-layout neural ELF | 508072444 | `e4c03234e1b29b0d5cd226b31d6b2c466824f24b4b539e8b1b4e02ceac6ab028` |
| Raw GPT/UEFI medium | 544210944 | `31d31b4c22099ab63f0a1aa6543e68a5d1eaf2888118b5c62451af9497e5049d` |
| Zstandard distribution | 448847917 | `e1a323c2c98e9f58d478a4f318ad3a253ce88e4d377f35ef4c1e939a318ada10` |

For a separately authorized physical test:

1. Inventory the board for x86-64 long mode, PAE/NX, SSE2 and SSSE3, a stable TSC, 8259 PIC and 8254 PIT compatibility, and a 16550-compatible COM1 UART at I/O address 0x3f8 on IRQ4. Verify the UART pinout and electrical level against the board documentation. Connect a 115200 baud, 8N1 serial console.
2. Check for at least 2 GiB installed RAM and a contiguous E820-usable window starting at 0x01000000 spanning the linked guest, plus space for the loader and firmware. Check that the existing firmware policy permits booting this unsigned removable loader. The loader expects a graphics-capable handoff. Runtime I/O uses COM1.
3. Decompress and hash the regular image first. Boot that exact file through OVMF and retain its serial transcript. Use a dedicated expendable USB medium of at least 1 GiB and identify it by serial number and capacity. The authorized operator writes the whole disk image to the dedicated medium and verifies the written byte range against the raw SHA-256. Keep system disks detached or unselected.
4. Use the board's one-time UEFI removable-device selection. Capture `REFLEX11 READY`, `/inspect` and `/test`. Compare the numerical candidate, confirmation, result and timer receipts from the sealed dialogue. Record hardware identifiers, firmware policy, RAM map, UART and calibration alongside the complete serial recording. A missing READY localizes failure before interaction. Record the last firmware or UART message before changing a board assumption.

In a separate serialized RAM grid the direct guest passed page inspection at 512 and 768 MiB. Under OVMF the 1,536 MiB configuration did not reach READY within 25 seconds. Both 1,792 and 2,048 MiB reached READY and passed page inspection. These sizes characterize the tested firmware path.

No physical board was available for v11. Secure Boot signing, APIC-only machines, USB-only runtime keyboards, alternate UART addresses and silicon timeouts remain unverified. A single physical boot or a finite set of numerical examples would not prove semantic correctness for other boards or inputs.
