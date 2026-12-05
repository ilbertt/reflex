# Persistent record workspace

A pad stores up to 64 signed i32 pairs. Each record supplies its own X and Y. A confirmed cell iterates records in insertion order, calls the installed gate and skips records with a zero result. For each remaining record, another installed computation consumes X, Y, ACC and LAST. Checked overflow preserves the last committed result. The reusable cell executor comes from v12. V13 adds the second record field, append and revision-pinned append subscriptions.

| Command | Effect |
|---|---|
| /records pad | Replace a pad with an empty typed record collection |
| /append pad x y | Append one pair and execute subscribed cells for this pad |
| /get pad | Report pad revision, record count and both columns |
| /bind cell pad operation gate y carry | Draft cell using confirmed operation slots. Gate −1 accepts all rows; y applies only to scalar pads. Carry 0 starts the scan at zero |
| /preview cell | Compute draft result |
| /accept cell expected | Confirm a particular result and input snapshot |
| /onappend cell | Subscribe the current confirmed cell revision to appends |
| /eval cell | Evaluate the current pad |
| /undo-cell cell | Recheck and restore prior cell definition |
| /cell cell | Inspect revision, dependency pins, evidence and counterexamples |

Append commits input before notifying subscribers. Each event scans the current collection, so carry 0 computes a fresh whole-collection aggregate. A stale subscription produces a STALE event and leaves the input in the pad. Reconfirm or restore the cell, then subscribe its new revision. Record execution does not invoke model inference. Persistence uses full-guest QEMU migration.

## Sealed session

The 68-step serial input in sealed-records.json was recorded from live answer-only discovery. Neither fixed replay nor restart uses a host oracle. Model proposals and typed program search run inside the guest. The human chooses slots, connects the filter, supplies rows and authorizes edits. The machine discovered the product, a reducer that calls the saved product and adds it to the incoming accumulator, and an integer difference used as a nonzero filter. The stateful composition grammar offers both ACC and LAST and all three checked arithmetic operators. No product-specific reducer is installed in firmware.

The first three records (2,5), (4,4), (−3,2) yield 4. The gate skips the equal pair. Appending (7,−2) yields −10. Removing the gate changes the result to 6. Undo restores the original calculation. Replacing the product with addition invalidates the dependent reducer and cell. Rollback rechecks both and preserves data and an unrelated running-total object. A new process then restores records, evidence, pins and subscription from the checkpoint. Appending (−4,−3) makes the result 2.

## Measured lifetime sequences

Each arm discovers six primitive functions across three independent sequences. Later tasks are scored on 42 numerical inputs including overflow. A repeat and an unrelated accumulator acquisition follow. Same-policy empty and composition controls hold the search policy fixed. Reuse depends on a verified slot and exact request key. In the verified-only arm, construction can consult the ordinary callable mask. The composition arms additionally propose typed combinations inside the candidate cap. Historical archived search graphs include equivalent proposals for all three later goals. None matched earlier training or confirmed objects in the audited sources. stored_audit.py checks the contents of actual memory immediately before every new later task.

| Arm | Later correct | Wrong installs | Later replies | Primitive candidate executions | Accumulator regression |
|---|---:|---:|---:|---:|---:|
| A, empty each request | 0/3 | 2 | 7 | 5,644 | 3/3 |
| A, ordinary exact cache | 0/3 | 2 | 7 | 5,644 | 3/3 |
| A, verified executable memory | 0/3 | 0 | 6 | 5,138 | 3/3 |
| A, compositional memory | 2/3 | 0 | 7 | 6,540 | 3/3 |
| D, compositional memory | 3/3 | 0 | 7 | 4,693 | 2/3 |
| D, empty each request (supplement) | 0/3 | 0 | 3 | 2,690 | 3/3 |

All retained original objects passed their 42 probes after the unrelated request. D plus memory abstained on one new regression request. All three correct D compositions reused on immediate repeat. D spent 36.49 active guest seconds on the later tasks with composition versus 34.26 with empty memory. A spent 0.50 seconds with composition and 0.42 with empty memory. These measurements include concurrent local QEMU workloads. The confirmed acquisition benefit is descriptive for three bounded sequences. Each additional candidate instruction and integer interface constrains the space of possible workflows.

## Reproduction

Run machine/replay.sh with the absolute path to the restored direct ELF, a new output directory, and optionally the GPT disk and OVMF directory. Each lifetime arm/sequence boots a fresh guest. Active search budgets exclude operator wait and are enforced inside the machine. machine/PROTOCOL.md fixes the task sequences. machine/HARDWARE.md covers first boot on a dedicated board; this release has emulated hardware evidence.

The direct and UEFI demonstrations both passed; two independent builds matched for each ELF and the GPT disk. The fixture ran 60 named checks, including protected workspaces, rejected updates and events. The no-text audit counted 128 numerical candidate graphs and 547 rows in the sealed run. 64 checked calls to the reducer (ACC=0) took a median 7.99 µs in the guest and 1.44 ms over UART, with no neural forward during calls. The standalone.cast recording preserves timestamps and output order.
