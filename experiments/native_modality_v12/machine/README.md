# The v12 computational notebook

The guest boots with four empty executable slots, four empty data pads and four empty notebook cells. Natural-language requests reach the resident numerical generator. The guest compares candidate programs in a temporary CPL3 environment, takes up to three concrete replies and installs a surviving executable only after confirmation. The new notebook keeps signed data, cell state and confirmed computational behavior in separate records.

## Two live demonstrations

The 55-step **composition** recording starts with two independently generated functions. The user asks for the square of a product. In verified composition mode, the learned proposal ranks compatible objects, a bounded search proposes numerical CALL wiring, and three numerical answers select the confirmed graph. The selected graph first calls slot zero, then passes that result to slot one. The user subsequently binds data to the resulting operator. The host sends no callee IDs or graph edges during synthesis.

Two cells apply that operator to different stored data and parameters. The guest rejects the incorrect proposed output 63, records the counterexample and accepts 64. A timer computes 144 for the other cell. Changing the multiplication leaf to addition contradicts the composition's saved examples and blocks both cells. Rolling back that leaf triggers successful replay of the original evidence, reinstalls the dependent composition and rechecks both cells. Two raw arrays, the latest results and the counterexample survive the correction. The same sealed 55-step script passed direct boot and OVMF.

The 46-step **collection** recording focuses on iteration. A generated difference function supplies a nonzero gate, filtering out a sentinel. Another generated function adds each selected reading to ACC. After obtaining 3 and then 10, the user requests a new operator that adds squared readings. The data are preserved, an incorrect expected total is rejected, and a real timer event produces 39. Rolling back the binding keeps the current state and produces 46. A second data pad reuses the already confirmed operators and returns 45. The substrate provides iteration and a conditional call. The gate and arithmetic come from the live candidate process. Human commands designate data sources, destinations and event times.

Both scripts were sealed after exploratory dialogues. Each new boot generates fresh candidate rows, requests the same examples and checks the prerecorded human answers. The transport does no inference or repair. The final composition transcript contained 88 numerical candidates and 420 four-integer rows. A separate static check verifies the resident generator, discovery, verification, installation and execution symbols in the linked kernel.

## UART operations

Use the [v11 transaction protocol](../../native_modality_v11/machine/README.md) to issue ordinary-language requests, answer a `QUESTION`, confirm, correct or revoke. The v12 additions follow.

| Command | Behavior |
|---|---|
| `/discover N` | Select a discovery policy for a request. Modes 0–6 are defined in the [discovery protocol](../discovery/PROTOCOL.md). |
| `/memo 0\|1\|2\|3` | Set the retrieval policy. Mode 0 disables exact-key hits. Mode 1 allows a current confirmed exact key without replay. Mode 2 verifies the stored examples and dependencies. Mode 3 also generates bounded call compositions and input substitutions from verified leaf objects. |
| `/memory` | Print binary input/output types, read mask, possible LAST update, callee pins, source/rank, verification scope, known contradictory probes, current revision and prior version. Integer type 1 is signed i32. Scope bits 1, 2, 4 denote ABI type checking, empirical examples and explicit confirmation. The semantic-proof field is zero. |
| `/probe X Y ACC LAST` | Execute the current confirmed object in isolation under explicit scalar inputs. `PROBE_RESULT` reports slot, version, X, Y, ACC, LAST, checked status and value. This does not mutate LAST or count as a committed invocation. |
| `/put PAD [V ...]`, `/get PAD` | Replace or inspect a 0–64 item signed integer collection. An empty collection is valid. Each write advances its revision. |
| `/bind CELL PAD OP GATE Y CARRY` | Create a provisional typed binding. Each input becomes X, Y stays fixed, and a resolved nonzero gate permits the operator call. Gate −1 is unconditional. CARRY 0 initializes ACC to zero, CARRY 1 initializes it to the cell's retained result. Each call receives the pre-transaction LAST. |
| `/preview CELL`, `/accept CELL VALUE` | Run on the bound data without mutation, or compare human-supplied evidence and atomically install the binding. VALUE also accepts `overflow`. Changes to the data revision, cell state or operator versions stale the draft. |
| `/eval CELL`, `/tick CELL MS` | Run the confirmed cell now or schedule one timer delivery (1–60,000 ms). The timer pins cell and input-data revisions. Only successful completion changes the cell result. `CELL_RESULT` and `CELL_EVENT` include prior/new state, checked status, data revision, calls and foundation forwards. |
| `/cell CELL`, `/undo-cell CELL` | Inspect bound types, revisions, accepted sample inputs, retained evidence and known contrary answers, or recheck and restore the prior binding while preserving the newest state. |
| `/reset` | Clear the in-memory workspace. Persistent process-exit restoration uses the opaque checkpoint described below. |

Each scalar slot keeps up to three confirmed observations, up to four known counterexamples, and one prior object revision. A cell saves the observed entire collection, its prior LAST, expected status/value, one prior binding, and its latest rejected answer. When a linked object changes, the guest reruns the saved observations using the current leaf versions in isolation. Success reissues a confirmed revision; disagreement retains the stale executable and blocks use. Cells independently replay their collection evidence. Restoring a compatible earlier leaf can make the original composition eligible again. This establishes finite empirical compatibility. It does not prove that an arbitrary change preserves behavior for all inputs.

## Matched acquisition and scope

All six workflows acquired both prerequisites from the same raw constituent requests. The empty-memory and ordinary-cache arms then explicitly cleared those constituent slots before the destination task. Before a repeat, the empty-memory arm also clears the acquired target and its examples. The ordinary-cache arm retains its exact key. The verified-memory arm retained the constituents and the original validated CALL route. The compositional arm also ranked and searched general typed connections among the available leaf objects. These two arms share active-discovery policy 5. All four arms have matching policy and reply budgets on destination requests. Composition generation uses part of the existing candidate budget. Source 12 indicates general two-object wiring; source 13 indicates a verified-object input substitution into an emitted numerical graph. Ranking and hypothesis construction by these mechanisms are deterministic; the constituent computations themselves were generated and confirmed independently.

| Arm | Correct first installs | Incorrect installs | Abstained | Reuse hits | Questions |
|---|---:|---:|---:|---:|---:|
| Empty memory | 2/6 | 0 | 4 | 0 | 13 |
| Ordinary cache | 2/6 | 0 | 4 | 2 | 13 |
| Verified memory | 0/6 | 2 | 4 | 2 | 13 |
| Verified composition | 6/6 | 0 | 0 | 6 | 17 |

All six compositional outputs used native CALLs and agreed on 252/252 checked follow-up CPU calls. The comparison includes familiar controls. B and F have equivalent trained examples under the scalar invocation contract. A, D and E have equivalent archived proposals. E matched an unselected v11 model parent at rank 31. C differed from all 3,187 audited prior proposals and every audited training or retained object. Only the compositional arm solved C. Six tasks and repeated measurements of those tasks do not establish population accuracy. The four modes share the same explicit installation gate. Exact caching here measures reuse after a user-confirmed installation.

## Building, replaying and resuming

Set the V12 model asset paths to the restored v10 numerical heads and Q8 weights as documented in the parent experiment. The direct/UEFI builds use Clang, LLD and llvm-objcopy 23.1.5. The firmware packager uses mtools 4.0.50 and the pinned Limine loader checked in `firmware.py`.

```bash
pkg=experiments.native_modality_v12.machine
v=experiments/native_modality_v12
bash "$v/build.sh" /tmp/reflex12-direct standalone
python3 -S -m "$pkg.sealed" --image /tmp/reflex12-direct/reflex-v12.elf \
  --script "$v/machine/sealed-composition.json" --out /tmp/comp.json
python3 -S -m "$pkg.sealed" --image /tmp/reflex12-direct/reflex-v12.elf \
  --script "$v/machine/sealed-notebook.json" --out /tmp/notebook.json
python3 -m "$pkg.checkpoint" --image /tmp/reflex12-direct/reflex-v12.elf \
  --store /tmp/reflex12-fresh.state --out /tmp/restored.json
```

The checkpoint driver migrates the complete paused guest into a new local file, allows the first QEMU process to exit and starts a different process from that file. It compares all four slot states, both data arrays, cell revisions/evidence, rejected answers and dependency pins. After restore an exact request reuses the confirmed composition. Two new signed readings on pad one drive a real event to 225; pad zero retains its earlier input. The reference checkpoint was 515,477,451 bytes. This is a QEMU process-exit guarantee. Cold power-loss storage on a physical board remains an open requirement.

## UEFI and dedicated hardware bench

The final direct ELF was reproduced twice byte for byte. Two GPT disks were also built independently and compared. The composition demo booted the raw image through OVMF and Limine on read-only virtual USB, reached READY in 10.74 seconds and completed in 18.41 seconds. Direct boot of the same demo reached READY in 0.293 seconds and completed in 8.36 seconds. Both ELFs have identical model bytes; the linked spans are 520,569,184 bytes. Isolated RAM trials exercised the direct image at 512/768 MiB and UEFI at 1,536/1,792/2,048 MiB. The 1,536 MiB UEFI configuration did not reach READY within 25 seconds; the other four configurations reached READY and passed page inspection.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Direct ELF | 508101124 | `4db309dd3f73e030bf94630fa18ff7ec3b31083cd7872d47753826d668777777` |
| Firmware ELF | 508101124 | `c851b2320567a659f1360b56256ab21e351d6777aba29e2a2bea20328ff68426` |
| GPT disk | 544210944 | `18684175c17db45c98c5da71f38223bca39ecb011fcaf3f47bd501828860267e` |
| Zstandard disk | 448869397 | `a78c99856cf84a10e650a3898245119b1b2324c83880c0e5312fcfb81fd30f5d` |

```bash
bash "$v/build.sh" /tmp/reflex12-fw firmware
python3 -S -m "$pkg.firmware" --kernel /tmp/reflex12-fw/reflex-v12.elf \
  --loader-dir /tmp/reflex12-limine --out /tmp/reflex12-uefi.img
python3 -S -m "$pkg.sealed" --image /tmp/reflex12-uefi.img --firmware-dir /opt/homebrew/share/qemu \
  --script "$v/machine/sealed-composition.json" --out /tmp/uefi-session.json
```

For a separately authorized dedicated board:

1. Inventory x86-64 long mode, PAE/NX, SSE2/SSSE3, stable TSC, 8259 PIC and 8254 PIT compatibility, and a 16550-compatible COM1 UART at 0x3f8 on IRQ4. Match the board's UART electrical level and pinout. Configure 115200 baud, 8N1.
2. Check the memory map for one usable region starting at 16 MiB and covering the full linked span. Allow loader and firmware space in addition; 2 GiB is the emulated reference. Confirm the existing UEFI policy permits the pinned unsigned removable loader and supports its graphics handoff.
3. Decompress and hash the regular image and test that exact file under OVMF. Use a dedicated expendable USB medium of at least 1 GiB. Identify the medium by serial number and capacity. The authorized operator writes the complete GPT image to that medium, verifies the written byte range against the raw SHA-256, and keeps system disks detached or unselected.
4. Use one-time UEFI removable-device selection and capture serial output. The path is EFI/BOOT/BOOTX64.EFI → Limine → the Multiboot1 kernel. At READY collect `/inspect` and `/test`, then reproduce the recorded questions, answers, signed results and timer events. Preserve the hardware inventory and final UART lines if the boot stops early.

No physical v12 run was performed. USB-only keyboards, other UART addresses, APIC-only interrupts, Secure Boot signing and physical timing margins remain unverified.
