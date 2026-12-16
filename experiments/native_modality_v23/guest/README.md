# Guest numerical transcription

[Panel lock](PANEL.md) · [Requests](panel.json) · [Training corpus](corpus.py) · [Model](fit.py) · [Resident inference](program23.inc) · [Adjudication](live.py)

The guest trains a dedicated student from scratch on Boat and runs it from embedded weights under QEMU with networking disabled. It shares the host R4 postfix language for a scalar subset. This experiment measures the feasibility of the interface. It does not measure transfer from the GPU coding backbone.

The 4,096-bin character, word and bigram encoder uses the v17 hash and training-only document frequencies. Learn a 96-dimensional projection, numerical token embeddings, positions and three causal residual layers with delays one, two and four. The output has 48 classes, including STOP. Seed 2301, batch 64, AdamW with cosine decay from 0.003 to 0.00035 and pre-clipping norm bound 1. Export the final step 1,500 in float32. No prompt examples, retrieval, test answers, grammar mask or repair enter the neural forward pass.

Training uses four wordings per tape. One operand is state or length for binary expressions, the other is state, length or an integer from zero to 15. Output can keep state or set it to length. The generator excludes every tape matching a panel task on 30 fixed combinations of length and state, including commutative reversals. These inputs establish a finite separation check. All prompts for scored requests are new, but the vocabulary and expression structures are largely familiar. G0, G1, G3, G4 and G5 are close to training syntax. G2 and G6 use less familiar wording. G7 combines two operators, a depth absent from student training. The repeated unscored setup is intentionally in training. Each modification restates its full target. The student gets no previous program, and the engine splices the generated replacement into the persisted graph.

The model emits up to twelve postfix tokens plus STOP. The compiler reserves an array handle, creates scalar definitions in emission order, and rejects underflow, surplus stack, unknown tokens and missing or misplaced returns. Token 1 reads the original state, 2 reads length, 32 through 47 are literal values zero through 15, and 10 through 14 are addition, subtraction, multiplication, less than and equality. Token 28 consumes output and next state. No loop, call, branch or array indexing is covered by this student. A successful expansion is checked by the existing G19 lowerer. Nine visible checks precede any admission and only the initial three stay with the program. Wrong-scope approval must fail without mutation. The driver requires worker, column, generation and graph hash approval. It saves the workspace to a disposable disk, kills QEMU, verifies the restored program and worker and appends a row without another inference. On replacement it checks previous and recovered revisions too.

The guest command is `/stack23 slot column change` followed by three result and state pairs, six status, result and state triples and the request. Only the request enters inference. All eight final requests get one attempt even if a setup failed. The runner compares raw numerical tapes with two lowerers and the checked VM on 96 additional inputs after all attempts. No model is selected on final outcomes. The setup, proposals, probes, failures, admissions, cold-restoration counters and installed graphs are saved in live23. Use the same verified v19 base, historical exports, CPU interpreter and QEMU setup as the parent replay, including REFLEX_V22_STUDENT. OUT and BASE must be absolute paths.

```bash
g=experiments/native_modality_v23/guest
for phase in build test live legacy videos; do
  bash "$g/system.sh" "$phase" "$OUT" "$BASE"
done
python3 -m experiments.native_modality_v23.guest.assets pack "$OUT"
```

Archive model and live23 with hard links dereferenced. Preserve the boot bundle and videos/direct-0.mp4 through direct-7.mp4. The tests exercise feature and output agreement, causality, malformed tapes, the entire training vocabulary and held-out examples. Previous storage interruption, concurrency, recovery, isolation and protected execution checks run against the rebuilt kernels.
