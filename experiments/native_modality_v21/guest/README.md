# A numerical student with checked executable memory

V21 adds `/learn21` to the disconnected graphical x86-64 guest. The controller operates on six-word numerical G18 graphs, fitted directly to the training corpus. It has no language decoder. The independently trained resident network and the larger RunPod transformer are different models. This deployment cannot establish pretrained transfer.

## Frozen experiment

Fit the fixed seed 2101 resident network on Boat using the dispersed training file. Take up to 4,096 seeded training programs excluding allocation, free and mutable stores. Hash request words into 1,024 bins, weight by inverse square root document frequency, normalize and apply a learned 96-channel ReLU transform. Independent positional heads predict one numerical graph row or STOP for each position. Each position has 31 frequent training rows plus STOP. Ignore rare rows in that position's loss and count them in fit.json. A missing termination signal rejects the proposal. There is no scan template or assembly parser and no enumeration in this first pass. The dictionary does constrain which operations, literals and bindings are available at each position.

Adam runs 600 updates with replacement at batch 64, learning rate 0.01 and a fixed last checkpoint. Training stores no text in the image. Preserve the byte-identical input list, model/guest.bin and model/fit.json, which also records the training IDs supplying executable memory. Use a single NumPy BLAS thread.

The guided arm first proposes the complete numerical graph before any example check. It also scores up to 1,024 stored graphs by mismatches to those predicted rows, weighting opcode disagreements more. The unassisted control skips inference and orders the same bank by graph length. Both check at most 96 bank entries, then try up to 48 numerical edits of a best partial match and up to eight edits per ranked memory item, stopping at 512 total attempts. Edits change arithmetic operations, constants and conditional successors. Attempts can repeat. Revalidate every graph with the resident type, scope and lowering checks. Do not confuse successful retrieval or deterministic edits with direct generation. An installed replacement uses a private splice at whole-block boundaries and retains compatible state through the existing transactional admission path.

## Admission

The command contains the slot, column, change flag, inference flag, three ordinary public output and state pairs, six additional public triples and the request. Triples encode R16 status, result and resulting state. An expected arithmetic trap uses status six, result zero and the original state. Each evaluation is isolated with a 4,096-step limit and requires input preservation.

| Input | State | Role |
|---|---:|---|
| 2, −3, 4, 0 | 5 | Stored example |
| empty | −2 | Stored example |
| 3, 6, 0, −1 | 1 | Stored example |
| −1 | −1 | Distinguish length from twice the positive count |
| 1, 1, 1 | 1 | Distinguish count from squared count |
| 2147483647, 1, −1 | 3 | Intermediate overflow followed by cancellation |
| 0, −3, 2, 2 | 2 | Zero boundary and repeated matches |
| 3, −2, 4, 5 | −2 | Mixed signs |
| −2147483648, 0 | 0 | Signed minimum |

Each three-example survivor faces the six challenges in order, stopping at the first mismatch. For the remaining candidates the guest also checks two unlabeled inputs, a mixed-sign array with zero and four equal positive readings. Reject if candidates disagree on these inputs or a non-arithmetic fault occurs. This fixed guest check is separate from the host probe-selection study. Agreement does not prove correctness.

A draft needs explicit confirmation. Read the four integers from SCOPE21 and enter `/admit answer slot column generation hash`. The answer is the first public example's result. A mismatched confirmation cannot publish the draft. The hash checks consistency and provides no authentication. The three original example pairs are persisted, while the additional observations and candidate pool are transient. Existing graph inspection, persistence, rollback and recovery use the G19 disk format.

## Boat replay

Run from the repository root with an absolute output path OUT, the verified v19 replay root BASE and the dispersed training JSON TRAIN. Link the v10 and v11 ignored inputs as for v20. Set REFLEX_V20_STUDENT to the verified v20 model/guest.bin. Set QEMU_ROM as in the v19 replay. PANEL must be the sealed guest.json beside manifest.json.

```bash
g=experiments/native_modality_v21/guest
bash "$g/system.sh" build "$OUT" "$BASE" "$TRAIN"
bash "$g/system.sh" test "$OUT" "$BASE"
bash "$g/system.sh" live "$OUT" "$BASE" "$PANEL"
bash "$g/system.sh" legacy "$OUT" "$BASE"
python3 -m experiments.native_modality_v21.guest.assets pack "$OUT"
```

The test stage compiles the additional probes against R16 and repeats the v20 interrupted replacement and checkpoint tests against the new mechanism image. Legacy reruns the earlier live, protection, scheduling and crash checks. The paired gate hashes the embedded student and panel before boot. It submits every request in both modes, including both live prerequisite requests, types one deliberately wrong scoped confirmation before every actual confirmation, and checks restored graph identity and fresh input with zero cold forwards. The final two requests require a correct prerequisite. Record all raw evidence under live21 including frames, decisions, trials, disks and scoring. Only after both arms finish does the offline scorer check the hidden tests and direct outputs. Preserve hard-linked frames with tar --hard-dereference. The restore command is `python3 -m experiments.native_modality_v21.guest.assets restore "$DEST"` after the image metadata and delta bundle are published.
