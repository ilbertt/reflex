# Reflex v14 — A personal data workspace

Start from an empty guest, import records, ask for a calculation, verify concrete examples and attach the resulting executable to incoming rows. A 22,604-byte snapshot carries the typed data, confirmed graphs, dependencies and examples across cold boots. The new guest reconstructs executable pages and checks the saved evidence before accepting the workspace.

[Research report](REPORT.md) · [Measurements](results/metrics.json) · [Interactive expense and inventory sessions](machine/README.md) · [Physical compatibility](HARDWARE.md)

## Start an interactive session

With Python 3.11+ and QEMU installed, run the following from a fresh checkout. The first download uses the prior public model section plus the new image bundle. Later boots use only the completed ELF.

```bash
git clone --branch experiment/native-modality-v14 --single-branch https://github.com/ilbertt/reflex.git
cd reflex
git config core.hooksPath .githooks
pkg=experiments.native_modality_v14
python3 -S -m "$pkg.assets" restore --dest /tmp/reflex14-images --only reflex-v14.elf
python3 -S -m "$pkg.machine.console" --image /tmp/reflex14-images/reflex-v14.elf
```

You can also use the [complete standalone ELF](https://github.com/ilbertt/reflex/releases/download/native-modality-v14-evidence/reflex-v14.elf) with the console. The terminal translates the guest’s numeric questions into readable prompts. Use `:raw` for every numerical receipt, `:brief` to return, and `:quit` to exit. Commands that start with a slash run in the guest.

## Try a transaction record

Enter the following one line at a time. The three fields store signed hundredths, a day number relative to your own starting date and a category key. This example uses 1 for reimbursable and 0 for personal.

```text
/synth 2
/guide 1
/compact 1
/memo 2
/table 0 2 3 4
/row 0 1250 41 1
/row 0 975 42 0
/row 0 -200 43 1
/export 0
/project 0 0 0 2
/use 0
Multiply the two inputs.
```

For each question, return X times Y using `/answer N`. If a second step appears, use the new X and return the final result. Confirm with `/confirm` once the guest reports readiness. Next enter `/memo 4`, `/use 1`, then `Keep a running total by adding the product of the two readings to the accumulator.` Answer with ACC plus X times Y, following any second step, and confirm. Use `/answer overflow` if an intermediate exceeds signed 32-bit range. An unresolved request can abstain.

```text
/bind 0 0 1 -1 0 0
/preview 0
/accept 0 1050
/onappend 0
/row 0 425 44 1
/eval 0
:save claims.rx14
:quit
```

The expected selected total is 1,475 hundredths. Start the console again, enter `:open claims.rx14`, then `/row 0 150 46 1`. The update should show 1,625. Use a new filename to save another snapshot. The table’s general category field accepts any nonnegative integer. The example uses its value as a multiplier, so use only 0 and 1 for this calculation.

The [complete walkthrough](machine/README.md) also demonstrates a staged import, correction, a changed rule, dependency rejection, rollback, and a second report. The inventory session uses a different schema and ordering. The two recordings render the verified serial dialogues with the verbose numerical events and snapshot payload omitted from the display. The evidence archive retains the raw traffic.

## Reproduce the study

See the [build and replay guide](study/REPLAY.md) for split-host verification. Boat ran the Linux build and independent analysis. RunPod executed the neural guests and matched controls. The original historical and new artifacts are checksum-addressed in the [evidence manifest](results/artifact-manifest.json). The [release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v14-evidence) includes the rankers, boot assets, raw experiments, and [expense](https://github.com/ilbertt/reflex/releases/download/native-modality-v14-evidence/standalone.cast) and [inventory](https://github.com/ilbertt/reflex/releases/download/native-modality-v14-evidence/inventory.cast) recordings. [Contribution ledger](DELEGATION.md)
