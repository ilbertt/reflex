# Resident graph transactions and acceptance protocol

[panel.json](panel.json) fixes six human requests. The first four and the stateful fifth start in separate empty workspaces. The sixth requests a modification after restoring the fifth. Even if the fifth fails, the sixth must be sent to a restarted machine. A missing original blocks acceptance of a change. Do not retry with a selected phrase, supply a reference or move the positive control into the panel.

## Interfaces

The guest reads keyboard commands. In `/new19 slot column y0 s0 y1 s1 y2 s2 request` and `/change19` the three supplied pairs are user replies containing the result and final scalar state on the following examples.

| Column | Initial state |
|---|---:|
| 2, −3, 4, 0 | 5 |
| empty | −2 |
| 3, 6, 0, −1 | 1 |

Only the request goes to the initial proposal model. Revisions may use the three observations. No text program parser, reference implementation, hidden case or host-side ranking enters admission. The workspace contract requires no visible change to the input column. Confirmation with `/admit y0` repeats the first reply. The existing job manager must accept the live table revision, queue and timer checks before any publication. A confirmation tests three probes and cannot prove correctness.

`/object 0` returns the admitted graph plus executable. `/rebind19` takes the same slot, column and six answer words, followed by action index, field and replacement integer. That low-level mechanism is reserved for the separate interrupted-edit tests. It consumes no inference. It is forbidden in the scored dialogues.

## Resident model

This freestanding model trains from scratch. It has no pretrained backbone or access to the host decoder. A 1,024-bin frequency-normalized word hash feeds learned 96-channel request and position features. An affine decoder predicts STOP, the next operation and non-value fields independently at each position. The runtime allocates destination handles in definition order. For each value operand a learned 16-channel query attends to keys for earlier, compatible definitions in the live block. Each key adds embeddings of the producer position and actual predicted operation. The block resets on every label. Calls and outgoing arguments admit either kind at selection time and require matching signatures before execution. The guest emits PTR19 records with source definitions and ports. A missing legal source, unsupported allocation or failure to stop within 48 actions aborts the proposal.

The change path compares the predicted rows with those stored in the workspace. It issues only the differing numerical inserts, replacements and deletes against a private copy. This aligns by position and predicts the target afresh. It does not learn a minimal edit script. A rejected proposal cannot replace the original. The low-level rebind path separately exercises an in-place single-field edit without predicting another graph.

A second head learns one numerical edit on a valid graph that fails the probes. Inputs include the position hidden state, the current numerical row, actual outputs and requested outputs including scalar state. Effect features clip to ±16 and divide by 16. The head scores a site, then a replacement value or binary operation. Compatible-value filtering and the original validator apply again. No search runs after that edit. This limited correction cannot insert whole missing blocks, handle traps or fix arbitrary invalid graphs. See fit.json for the number of real, one-field training prediction errors retained. Additional synthetic mutations only enter if actual checked execution distinguishes them from their verified target. No hidden examples inform this resident head. Its supervision is much narrower than the host study.

The generator uses seed 1901 and up to 1,200 full-batch AdamW updates. Starting at update 500, training can stop on exact training reproduction with loss below 0.001 at a logged checkpoint. The repair fit then runs 450 updates. The corpus and protocol hashes, measured counts and export digest are written to fit.json. The protocol is fixed before scoring. The guest driver hashes the actual model inside the ELF weights section and saves seal.json before starting the first virtual machine. It records action, pointer and edit receipts, checks that no earlier decoder was used, and reconstructs changes from the numerical receipts after all decisions. Neither head contains a text-generation interface.

## Persistence

The G18 six-word numerical ABI is unchanged. The G19 resident subset accepts up to 96 graph actions, 32 functions with one scalar or input reference argument each, 32 function-local block handles, and 15 definitions per block. It uses definition-order register assignment and the G18 simultaneous-copy primitive with register 15 for cycles. Non-root calls resolve through an entry table. Branches relocate only within a function. The model cannot access executable addresses. Checked R16 handles arithmetic, calls and recursion, bounds, staged scalar updates and the 4,096-step worker quota. Input data is copied per invocation. Scratch allocation, byte arrays and free are outside this guest subset.

The two graph objects occupy the unused tail of the fixed 8,192-word job area in format 3. The checkpoint remains 57,416 bytes. Existing job records retain their offsets. Each graph has a format version, generation counter, used length, up to 96 rows and eight evidence words for confirmed pairs, column binding and probe count. The lowered program, scalar state, table revision and first answer remain inside the associated worker. The worker's four decision words bind the graph marker, generation, graph hash and program hash. Disk writes still use the v18.1 three-slot store and elapsed-time ATA polling. Older workers with no symbolic representation require zero graph metadata. Never use an older guest to write the upgraded volume.

Before admission and recovery the machine validates structure, definitions, uses, parameter types, edges, functions, zero padding and code size. It lowers again and compares the entire program buffer and replays all three confirmed examples. It publishes only after the remaining workspace checks pass. Checkpoint CRC and internal hashes detect accidental changes. They provide no authentication. A rollback restores the worker, editable graph, dependencies and table data together. Speculative drafts, neural activations and current requests are excluded.

## Commands

From the checkout root on Boat, run the witness and C differential checks with system Python, C11 and UBSan.

```sh
python3 -m experiments.native_modality_v19.guest.goals > "$OUT/witnesses.json"
python3 -m unittest -v experiments.native_modality_v19.guest.test_lower
```

On RunPod the resident fit CLI is `python -m experiments.native_modality_v19.guest.fit "$PAIRS" "$OUT/guest"`. Point REFLEX_V19_VM to the Boat-built R16 shared library. Keep guest.bin, fit.json and corrections.json together. Freeze the binary digest before any acceptance request. Use the existing v17 linker input list with the graph19 build selector on Boat. Set REFLEX_V17_STUDENT and REFLEX_V18_STUDENT to the verified older exports and REFLEX_V19_STUDENT to guest.bin. The model symbol is student19 and requires little-endian magic R19S. Keep older commands available. Use a new directory for the following checks, with the original v18.1 live archive extracted under OLD.

```sh
p=experiments.native_modality_v19.guest
python3 -m "$p.demo" "$ELF" "$OUT/live"
python3 -m "$p.safety" "$ELF" "$OUT/live" "$OLD/graph/seen/disk.raw"
```

The demonstration saves per-request and cold-boot transcripts, image frames, virtual disks and guest-demo.json. Store those outside Git. Each proposal must leave committed state unchanged. A rejected or malformed graph stays rejected. Newly appended inputs, cold forward count and graph identity are checked even on failure. Only after all dialogues finish, an independent host scorer tests the emitted rows on 72 withheld cases with signed extremes, state changes, empty and full-length arrays and randomized values. [goals.py](goals.py) contains offline witnesses and verifiers. A correct answer requires both user-driven installation and correct results through restart. The callable composition must include at least two calls. The product threshold is four of six with a multi-block success, an actual correction or behavioral change and no wrong installation. Control attempts use the exact trained size and save-size prompts and are excluded.

The isolated safety driver exercises stale data, contradictory evidence, semantic disagreement after recalculating hashes, edits to restored graphs, forced shutdown before admission and persistence, five interrupted save phases, rollback, working cold edits without inference and an old lowered-only worker. These tests use disposable copies of the familiar control and v18.1 disks. They require a genuinely successful familiar dialogue. Failure of that control blocks this safety suite and must be reported.
