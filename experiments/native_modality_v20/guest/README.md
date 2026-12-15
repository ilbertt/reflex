# Resident structural discovery under emulation

The guest reads a human request and three pairs of public result and final state. In each pair the guest runs the program on a fixed, visible input and initial state.

| Input | Initial state |
|---|---:|
| 2, −3, 4, 0 | 5 |
| empty | −2 |
| 3, 6, 0, −1 | 1 |

The keyboard command is `/seek20 slot column change neural y0 s0 y1 s1 y2 s2 request`. The two flags select replacement of a previously committed worker and neural guidance respectively. On a successful draft the user confirms the first example with `/admit y0`. Use `/object 0` to inspect the first worker and `/persist` to checkpoint the workspace. The three public checks are fallible. A committed program can still fail hidden tests.

## Frozen policy

The independent resident student has 1,024 hashed word counts, inverse square root document frequency weighting, L2 normalization, a 96-unit ReLU layer and 29 logits over eight typed numerical choices. It uses no source parser, text decoder, historical executable object or host-side ranking. The NumPy fit uses full-batch Adam with seed 2001 and 400 updates. The final update is exported. Only training requests and their vectors are used. Training history records the loss and exact eight-field predictions **before** the indicated updates. This small, separately trained policy cannot establish transfer from a pretrained language model.

Both arms score all 21,600 assignments and retain up to 512. The neural score sums the chosen logits. Disabled guidance uses the negative count of nonzero fields, with no request interpretation. Ties in either arm favor lower mixed-radix indices. The guest expands the same region language as the host, with one traversal, inner control flow, carried values, checked scalar operations, a possible helper call and a state effect. Candidate ranking is static. Execution determines which candidate survives. The first graph that lowers and matches all three user observations becomes a draft. Each probe receives at most 4,096 steps. There is no retry after rejection at admission or after any hidden failure. Each TRIAL20 receipt binds a vector index to the hit count and three numerical observations. A negative hit count marks an invalid or unchanged candidate.

A change requires a compatible installed graph. The guest computes the changed interval, expands it to block boundaries and replaces those blocks in a private copy. The replacement can span multiple regions. The policy predicts a complete new vector even when only a subgraph needs to change. Rebinding and relocation use the existing G19 lowerer. Only a verified draft reaches the existing admission path, which also checks the table version and pending work, copies the previous worker state and runs the new program once. The stored object remains a G19 editable graph with its checked lowering. The storage format, three-slot rollback and ATA timeout policy are unchanged.

## Paired live gate

The driver checks the full embedded weight bytes and panel digest, then records source hashes and budgets before boot. Each arm uses fresh disks for six frozen dialogues. The last two include independently attempted setup requests and a change after restart. A failed setup disqualifies the corresponding change. The driver still sends the change request and records the outcome. The host supplies the keyboard, display capture, emulated disks and QEMU with networking disabled. Only the request and its public replies enter proposal generation. No reference graph or hidden result is sent to the guest.

Each installed behavior runs on a live table and on a new row before and after a cold boot. The driver checks table contents, graph identity, job state, zero cold inference and rollback of edits. Both panels finish before offline scoring. The verifier re-lowers each selected graph, checks the guest and host execution results, and requires exact hidden outputs, checked overflow, state, input preservation and fuel compliance. The summary distinguishes wrong setup installations, wrong requested installations and failures to install. A structural splice covers at least two blocks on one side of the edit. The splice count alone cannot prove that a new topology was discovered. Cross-check selected actions in `scored.json` against training topology before claiming novelty.

## Reproduction on Boat

Set OUT to a new absolute directory, BASE to the v19 replay root and TRAIN to the training JSON list. The checkout requires the verified v10 and v11 .runs inputs used by the v19 replay. PANEL must identify guest.json beside its immutable manifest.json. The legacy stage also needs QEMU_ROM.

```sh
g=experiments/native_modality_v20/guest
bash "$g/system.sh" build "$OUT" "$BASE" "$TRAIN"
bash "$g/system.sh" test "$OUT" "$BASE"
bash "$g/system.sh" live "$OUT" "$BASE" "$PANEL"
bash "$g/system.sh" legacy "$OUT" "$BASE"
python3 -m experiments.native_modality_v20.guest.assets pack "$OUT"
```

The test stage compares C and Python emitters and checks guest lowering across the entire vector space. A separate mechanism image enables six fault points at construction, replacement, binding and lowering, public verification, publication and rollback. Five checkpoint cuts use the existing disk hooks. The harness kills QEMU, verifies surviving generations and checks fresh execution without inference. The legacy stage replays earlier live, storage, protection and concurrency checks against v20 binaries.

Keep model/guest.bin, model/fit.json, cuts, live20, media and raw recordings outside ordinary Git. The live20 folder includes the seal, decision traces, hidden scores, summary, disk images, transcripts and frame sequences. The image packer writes images.json and the delta archive reflex-v20-images.tar.gz. Commit the compact manifest under experiments/native_modality_v20/results. Once published, reconstruct and verify both images using the versioned manifest and checksum-pinned public v11 tensors.

```sh
python3 -m experiments.native_modality_v20.guest.assets restore "$RESTORED"
```
