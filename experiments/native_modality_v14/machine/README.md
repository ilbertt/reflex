# Working with the personal data guest

From the repository root with the production ELF and QEMU installed, run

```sh
python3 -m experiments.native_modality_v14.machine.console --image /path/to/reflex-v14.elf
```

The Python terminal moves ASCII lines and snapshot bytes. All model calls, compilation, protected trials, comparisons, checks and arithmetic run in the guest. The raw serial terminal also works. Use `/help` for the abbreviated list, `/inspect` for memory and slot sizes and `/test` for the built-in fault and conformance tests. The production image starts empty. Typing `/reset` discards the current workspace, including unsaved edits.

## Expenses in hundredths

Enter these commands, one per line. The first four select the compact neural head, operand-aware guidance and verified memory. The table stores integer cents, a day number relative to a date you choose and a category key. This example uses 0 for personal purchases and 1 for reimbursable purchases. A negative amount represents a refund.

```text
/synth 2
/guide 1
/compact 1
/memo 2
/table 0 2 3 4
/import 0 1 2 3 4 3
/entry 0 1250 41 1
/entry 0 975 42 0
/entry 0 -200 43 1
/commit-table 0
/export 0
/project 0 0 0 2
/use 0
Multiply the two inputs.
```

A `QUESTION i X Y ACC LAST kind next` asks for the desired **integer result**. For kind 0, answer once. For kind 1, use the first result as ACC and repeat with X replaced by next. For kind 2, put the first result in LAST instead. Y stays fixed. Return the final answer. For example, a single product at X = −2 and Y = 3 needs `/answer -6`. Use `/answer overflow` if any checked operation leaves signed i32. Repeat until `READY`, then send `/confirm`. Use `/unknown` to abstain. A prompt alone never installs a function. `/memory` prints the actual numerical program and its evidence. `/probe 1250 1 0 0` checks a case without mutating LAST. If the machine abstains, the prior workspace stays live. No fallback report is installed.

Next ask for an operation that uses that product. For every question supply ACC plus X times Y. Confirm when ready.

```text
/memo 4
/use 1
Keep a running total by adding the product of the two readings to the accumulator.
```

Bind the learned operation in slot 1 to pad 0. Gate −1 accepts every row. The next zero is a default Y for scalar pads and is ignored for projections. Carry 0 starts a fresh scan at zero. Try confirming an amount that overlooks the refund, then correct it.

```text
/bind 0 0 1 -1 0 0
/preview 0
/accept 0 1250
/accept 0 1050
/onappend 0
/row 0 425 44 1
/cell 0
/eval 0
```

Expected receipts include `CELL_COUNTEREXAMPLE 0 0 1050 0 1250`, then a successful confirmation. The append should trigger a `CELL_EVENT` for 1475 cents. The first four numeric fields are cell, revision, status and result. This binary-category example assumes 0 or 1. The underlying category type allows any nonnegative key. Larger keys act as multipliers, so use a nonzero gate instead for arbitrary included categories.

To add a gross total, send `/memo 2`, `/use 2`, then `Keep a running total by adding the incoming x to the accumulator.` The answers are ACC plus X. After confirming, use the following commands to switch the first report to all expenses, undo the change, change it again, and keep a second report using the original product as a nonzero gate.

```text
/bind 0 0 2 -1 0 0
/accept 0 2450
/undo-cell 0
/eval 0
/bind 0 0 2 -1 0 0
/accept 0 2450
/onappend 0
/bind 1 0 2 0 0 0
/accept 1 1475
/onappend 1
:save claims.rx14
:quit
```

Relaunch the console and enter `:open claims.rx14`, then `/row 0 699 45 0`. Expect 3149 and 1475. Enter `/row 0 150 46 1` for 3299 and 1625. `/tables` shows all retained data. To change a program, use `/use slot` and `/replace new request`. `/correct i value` revises a numbered answer. `/constraint X Y ACC LAST kind next value` supplies an explicit example. `/rollback` rechecks the previous version. A failed confirmation preserves the active program. `/revoke` disables a slot when no active dependent uses it. Data stays in its own tables.

## Inventory for a single item

Begin a fresh guest. This table instead holds day, dispatched count and received count. Select received as X and dispatched as Y so the order differs from storage.

```text
/synth 2
/guide 1
/compact 1
/memo 2
/table 2 3 1 1
/row 2 100 0 40
/row 2 101 7 0
/row 2 102 9 2
/project 2 1 2 1
/use 0
Subtract the second input from the first.
```

Answer X minus Y and confirm. Use `/memo 4`, `/use 1`, then `Add the difference between the two readings to the accumulator.` Supply ACC plus the difference and confirm. Use `/bind 2 1 1 -1 0 0`, `/preview 2`, `/accept 2 26`, `/onappend 2`, `/row 2 103 11 4` to reach 19 units. The example in workflow.py then backfills a receipt of five units via an atomic import, saves the new balance of 24, boots a fresh guest and adds a dispatch of eight with a receipt of three. The expected final balance is 19.

## Ownership and limits

* Four tables hold 64 three-field records each. Type 1 is signed i32, 2 signed fixed hundredths, 3 a nonnegative day ordinal and 4 a nonnegative category key. No implicit date conversion, rounding or decimal parsing occurs. Columns, tables, pads, cells and slots are zero-based. The current computation interface sees two raw integer columns. A projection reserves a fresh pad. Choose another pad for a different projection.
* `/import id expectedRevision type type type count` opens a staged replacement. `/entry id a b c` only touches that draft. `/commit-table id` checks the version and row count before publishing. Use `/abort-table id` to abandon the edit. Existing tables keep their schema. A successful commit updates every linked pad before notifying subscribers. A failed aggregate leaves the input committed and the previous result unchanged.
* The four executable slots support up to 16 typed SSA rows and three labeled probes each. At most one level of CALL is inlined within 64 compiler temporaries and a 4096-byte RX page. Multiple calls can be chained through SSA results. A callee receives routed X and Y, zero ACC and its own retained LAST. Cell scans and probes leave the callable objects unchanged. A successful `/run X Y` updates the selected object's LAST.
* Candidate generation uses the compact numerical head on the first wave. `/compact 1` skips the optional foundation expansion. The learned score ranks typed mutations. The deterministic routing grammar explores literal placement on either port, two acquired leaves and stateful arithmetic. With `/memo 4` and `/synth 2` or 3, the same neural head also ranks eligible verified leaf graphs, then bounded pools of up to 128 type-checked routes before further numeric testing. CALL handles are canonicalized in order of appearance for this scoring step. `/memo 3` retains deterministic graph similarity and enumeration order. The model never changes verification conditions. Both modes share the 16 + 32 admission cap and the protected-execution limits. `MEMORY_POLICY` reports phase, wave, score count and label count. Phases 0 through 3 are leaf retrieval, single-object recurrence, literal routing and two-object routing. `MEMORY_OPTION` reports phase, wave, original index, pool size, ranked index, score times 1024, source and origin. `MEMORY_TICKS` and forward counts are included in `POLICY_TICKS` and `ACTION_COUNTS`. `OP_META` reports type, input mask, dependency mask, origin, verification scope and rejected-example count. Its formal-intent flag is zero. Confirmed labels and frozen input snapshots are empirical evidence.
* Code replacement runs within a single dispatch transaction. The guest saves live objects, tentatively recompiles and repins direct callers, tests their labels and tests affected cells on the original confirmed input snapshots. Any conflict or budget failure restores the original programs and pins before another event can run. Explicit edits to reports require a new confirmation. Keep one previous definition per slot and per cell. Earlier version history is bounded. Rollback preserves current data and LAST.
* The console's `:save FILE` creates a new file, and `:open FILE` replaces the workspace on success. Under raw UART, use `/save` and relay the signed CRC32, byte length and hexadecimal blocks via `/load bytes crc`, `/block hex` and `/restore`. The guest rebuilds linked programs from numeric rows in dependency order, rechecks labels and confirmed cells, verifies table schemas and projection values, and rejects corrupt input. Native pages, timers, unconfirmed drafts, import transactions and model settings are excluded. The format is tied to this little-endian guest layout. CRC32 detects damage but cannot prove who authored a file. Snapshots contain raw records and requests. Keep them private and open only trusted snapshots. Persistence requires an explicit save. The host provides storage transport.
* Serial status values are 0 success, 1 malformed, 2 stale or conflicting, 3 type mismatch, 4 unavailable handle, 5 quota, 6 arithmetic overflow and 7 clarification or refusal. Inputs are printable ASCII up to 1024 characters. The console prints asynchronous timer events at the next request. Read the UART directly for continuous timer display.

## Replaying and auditing

`python3 -m experiments.native_modality_v14.machine.workflow --image ELF --out DIR` uses simulated human answers during a development pass, saves the operator lines and independently replays them from an empty guest. For a sealed run use `--scripts PILOT_DIR` with a separate output directory. With `--firmware-dir OVMF_DIR` supply the boot disk as the image. Each run terminates the first process after snapshotting, checks a byte-for-byte round trip in a fresh guest and tests new events. The sealed scripts contain operator input, never executable rows. A failed generation or wrong result stops that workflow and leaves its transcript visible.

Run `machine.verify` with `--image ELF --out receipt.json` for production protection checks. Add `--fixture` only with the separately linked mechanism ELF. Run `machine.numerical` with `--kernel64 kernel64.elf --script DIR/expenses.script.json --transcript DIR/expenses.json --out audit.json` for the corresponding production paths. Use the same module prefix as workflow and repeat the audit with inventory. These checks cover the tested paths and fixed data, without proving unrestricted isolation or semantic correctness.
