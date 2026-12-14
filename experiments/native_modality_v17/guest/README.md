# Task-only standalone student

This is a portable comparison model trained on the verified train split, separate from the pretrained adaptation experiments. It shares their four-word numerical ABI. It has no imported pretrained parameters. Human requests supply ASCII word, word-pair and character fragments hashed into 4,096 bins. Document frequency determines feature scales. Unseen bins have zero weight. A supervised 96-wide prompt projection is summed with position and previous-instruction embeddings, processed by a ReLU network and projected to the next opcode. An opcode-conditioned readout selects the three arguments. Only legal field ranges and fixed zero fields are masked. The readout must choose destinations, register bindings, immediates, memory indices, branch targets and STOP. There is no list of applications, exemplar lookup, scan compiler, generated source, or textual model output in this path.

The model can emit 40 rows, opcodes 1–21, and immediates −16 through 63. Its local context is the preceding row and current position. It cannot emit all R16 programs. A STOP is required by step 41 and the kernel validates the entire emitted sequence. Invalid or unterminated sequences abstain. A legal candidate is a draft. The user supplies one expected integer result through the v16 confirmation boundary. That single result neither proves intent nor rules out unintended state changes. A successful admission requires the example, the pinned table revision, idle worker and bounded initial run all to pass. Later work executes only the stored numerical rows, with one scan per table event. There is no per-row re-inference. The kernel continues to enforce VM fuel, array checks and transactional state.

## Procedures

From the repository root, use a new output directory per run. Fit on RunPod with PyTorch and NumPy. Seed 1701, 600 full-batch updates and the final checkpoint are fixed before results. Training receives request features and verified rows. The fit code reads target rows outside training only to report exact equality. No reference text, hidden cases or held-out gradient enters the predictor.

```sh
python -m experiments.native_modality_v17.guest.fit "$PAIRS" "$STUDENT"
```

Transfer guest.bin, fit.json and predictions.json. The binary contains the R17S magic, schema version, width, row ceiling and little-endian float32 parameters. On Boat verify the binary against the archived fit digest and rescore independent C outputs directly with R16. The checker reports all C versus GPU mismatches explicitly. Float reduction order can differ. The C program is authoritative for standalone execution. Use Clang/LLVM, Python 3.11+, QEMU and mtools as for v16.

```sh
p=experiments.native_modality_v17
v=experiments/native_modality_v17
python3 -m "$p.guest.check" "$PAIRS" "$STUDENT" "$OUT"
export REFLEX_V17_STUDENT="$STUDENT/guest.bin"
bash "$v/build.sh" "$OUT/standalone" standalone
bash "$v/build.sh" "$OUT/fixture" fixture
bash "$v/build.sh" "$OUT/firmware" firmware
python3 -m "$p.machine.firmware" --kernel "$OUT/firmware/reflex-v17.elf" --loader-dir "$OUT/loader" --out "$OUT/reflex-v17-uefi.img"
elf="$OUT/standalone/reflex-v17.elf"
python3 -m "$p.guest.demo" "$elf" "$OUT/dialogues"
python3 -m "$p.guest.safety" "$elf" "$OUT/dialogues" > "$OUT/dialogues/guest-safety.json"
```

The build links the student after the existing v16 model tensors in the supervisor-only read-only weights section. Both production and test builds use the new decoder except for the intentionally isolated device probe. The generated kernel retains the original /task route and all existing v16 admission and disk commands. On recovery a tagged numerical job has its length, zero padding, row digest, syntax, evidence and table version checked independently of model inference. The digest is an accidental-corruption check, not authentication. Use only a trusted disk copy. Use new images for v17 to avoid passing generated v17 jobs to an earlier guest.

## Keyboard

The launcher in experiments.native_modality_v16.desktop also accepts the new ELF. Use a new marked virtual file with --new. Start with `/table 0 1 1 4`, `/row 0 6 13 1`, `/row 0 -2 14 0` and `/row 0 4 15 1`. Then request `/program 0 0 Add my readings together.` Job and column numbers are zero-based. The probe values are 2, −3, 4 and 0, with starting state 5. For a sum the desired answer is `/admit 3`. Inspect the actual job result before saving. Use `/cancel` on uncertainty. Use `/jobs` to see status, `/persist` to publish a generation, `/previous` to stage a rollback and `/recover` to reload the latest commit.

The demonstration always attempts primary unfamiliar wording, a second frozen wording and a seen positive control on separate blank disks. Each session requests a sum, appends a row, requests sum of squares, commits two generations, kills QEMU, verifies rollback and processes another row after a fresh boot. Failed generations remain failed. The trial never substitutes another program. A wrong installation counts as wrong even if the single example was accepted. The JSON workflow flag uses the small application fixture. For full algorithm results use the independent hidden-input counts in guest-check.json. The safety command separately tests snapshots of genuinely admitted jobs. A missing installation receives zero safety checks, not a positive verdict.
