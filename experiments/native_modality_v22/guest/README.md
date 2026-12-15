# Disconnected direct numerical trial

The V22 guest makes one autoregressive graph proposal per request. It has no retrieval bank, program dictionary, search, second attempt or deterministic repair in the scored path. Existing guest commands remain linked for historical compatibility. The live driver rejects any transcript that invokes their proposal routines.

## Student and interface

This compact CPU student is a separate experiment from the adapted transformer on RunPod. The guest has neither the host GPU runtime nor the host's pretrained coding weights. It cannot demonstrate transfer of those weights. Its request encoder uses the existing 4,096-bin ASCII word, bigram and character hash with training-only inverse document-frequency scaling. The model learns a 96-channel projection, absolute position vectors, numerical embeddings for the preceding opcode and three fields, and four residual causal layers with delays 1, 2, 4 and 8. Each output sees the request and at most 16 previous rows. A learned head chooses the operation including STOP. Three field projections additionally condition on the predicted operation. All weights are little-endian float32 in the executable.

Target functions and blocks are numbered by declaration order, destinations by definition order inside each block. The model chooses branch successors and call targets, parameter and argument structure, operations, constants, uses and state effects. The grammar enforces ordering of block delimiters, entry signatures and edge argument runs. Value ports can select compatible local producers only. These are masked absolute handle logits. The unchanged G19 lowerer independently checks producer kinds, joins, branch destinations, calls, code sizes and padding. No fixed traversal is inserted. This read-only input subset permits scalar control, calls, load, typed input references and persistent scalar state. Allocation, freeing and input stores are excluded. There are at most 96 graph rows and 15 producers per block. Immediates range from minus eight to 31.

The deterministic CPU PyTorch fit uses seed 2201, up to 4,096 supported training items, one randomly sampled training phrasing per item draw, 1,400 AdamW steps, batch 24, cosine learning rate from 0.003 to 0.00035 and gradient clipping at 1. The last checkpoint is exported, with no evaluation-based checkpoint selection. Training uses shifted ground-truth rows. Minibatch diagnostics in fit.json measure teacher-forced fields. Only live execution measures free generation.

## Dialogues

The guest command is `/direct22 slot column y0 s0 y1 s1 y2 s2 [six status/result/state triples] request`. All nine public replies come from the behavioral specification. The first three correspond to the [stored examples](../../native_modality_v19/guest/README.md). The other six are the labeled challenges from the [V21 guest protocol](../../native_modality_v21/guest/README.md). The neural proposal sees only the request characters. The guest then validates all nine responses with 4,096 steps per invocation, checked arithmetic and unchanged input. The three stored confirmations stay bound to the worker after installation. Extra challenges are transient. Matching these examples is insufficient to prove correctness.

The guest rejects any invalid or mismatched draft. A successful draft requires `/admit y0 slot column generation hash` using the four SCOPE21 integers. The driver tries a wrong worker scope first and verifies that no state changed. Each of eight dialogues starts with an empty workspace on a fresh marked virtual disk. It saves the workspace after adding a new input, kills QEMU, reboots the disk and appends another input. The graph, table and worker are checked across restart and the cold inference counter must stay zero. A missed installation stays a miss. A correct draft that failed installation cannot satisfy the product gate.

The seal commits to the guest panel, executable, embedded model, one-proposal budget and sources before first boot. After all eight guest instances have finished, the offline verifier checks the emitted numerical actions with two lowerers against 96 hidden cases and checks fresh table results against the reference on the actual state sequence. It records incorrect installations and abstentions separately. Keep all files under live22, including frames, compressed transcripts, decisions and virtual disks. Hard-linked repeated frames require `tar --hard-dereference`.

## Boat reproduction

Use the V21 prerequisites with single-threaded CPU PyTorch via TORCH_PYTHON and the verified V20 and V21 resident exports at REFLEX_V20_STUDENT and REFLEX_V21_STUDENT. BASE is the verified V19 run directory. TRAIN is an unsealed training-only JSON list containing actions, ID and words, or a single request if alternatives are unavailable. PANEL is guest.json next to its manifest. Set QEMU_ROM and prepare the v10/v11 ignored inputs as for V21. Use absolute paths, a fresh OUT and the repository root.

```bash
g=experiments/native_modality_v22/guest
bash "$g/system.sh" build "$OUT" "$BASE" "$TRAIN"
bash "$g/system.sh" test "$OUT" "$BASE"
bash "$g/system.sh" live "$OUT" "$BASE" "$PANEL"
bash "$g/system.sh" legacy "$OUT" "$BASE"
python3 -m experiments.native_modality_v22.guest.assets pack "$OUT"
```

The tests cover the resident feature encoding and export, causal masking, layout preservation, v21 challenge regressions and v20 interrupted transactions. The legacy runner checks the previous boot workflows, storage recovery, concurrency and protection on the actual V22 images. Publish images.json under the V22 results folder with the matching delta bundle on the evidence release. Restore verified media with `python3 -m experiments.native_modality_v22.guest.assets restore .runs/v22`.
