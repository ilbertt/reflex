# Numerical action scoring

The guest constructs a queue of up to four typed numerical alternatives.
The selected edit is executed against the answers received so far and
can become a parent in the search beam. The encoder reads the transformed
SSA program and the proposed action's origin. The [unchanged V13 action
loop](../../native_modality_v13/guidance/actions.c) still determines which
alternatives exist, handles ties by queue order and enforces the beam and
construction limits. A selected proposal can therefore alter the
future search path without ever being installed.

## What the ranker sees

`/guide 0` uses V13 features with a matched historical refit. The original
V13 checkpoint used a different exclusion list. `/guide 1` replaces
only the middle 49 inputs. The first 48 prompt token hash bins and last
25 answer-history inputs stay fixed. Select seeds 13, 37 and 73 with
`/seed 0`, `/seed 1` and `/seed 2`. Both selectors choose one checkpoint,
with guide 1 and seed 13 active on boot. The six read-only sets occupy
71,448 bytes of float32 data together. Each score uses 2,977 parameters.

The following positions are relative to the 49-element slice.

| Indices | Values |
|---|---|
| 0–6, 7–13 | Counts of ADD through CALL and the final operator, respectively |
| 14–28 | Five source components for each output argument in port order |
| 29–31 | Opcode of each direct producer, negative for predicates |
| 32–34 | Per-port sums of products of typed producer codes and consumer operator codes |
| 35–38 | Output depth, distinct callees, number of multiply used producers, total rows |
| 39–42 | Four bits of the edit method plus one, all zero for absent origin |
| 43–48 | Parent and donor source/rank, then the two edit coordinates |

X, Y, accumulator and retained result each contribute a different basis
vector. The fifth component encodes signed literal bit length with a
nonzero offset. Each interior operator propagates the source vectors of
its inputs with weights 1/2, 1/4 and, for SELECT's false branch, 1/8.
Each direct input of the final operation gets its own five-element
vector. A leaf result uses port one. CALL has two argument ports and
SELECT has predicate, true and false ports. References point to earlier
rows. Access is linear in graph length with storage bounded at 16 nodes.

The representation is lossy. Distinct immediates can share a bit length,
different paths can yield the same pooled values, and the ranker receives
only coarse parent ranks and sources for its ancestry information. The
verification and memory layers decide which objects may be called.
The scorer sees their number and argument wiring, but lacks callee bodies,
version and proof metadata. Two interchangeable slot assignments can
therefore score identically even if the actual objects have different
behavior. Relabeling tests keep prompt, order, wiring and mutation
provenance fixed. They do not test changes to numerals in a human request,
the ordering of the candidate generator or free renaming of SSA rows.

## Historical findings

Both arms used 3,491 training and 1,401 development examples after
exclusion. The V13 feature parity check covered all 4,892 retained
examples. A NumPy replay using the C accumulation order matched all
4,892 C scores for each of the six policies. Each of the six controlled
subtraction swaps had identical legacy features and scores. The new
encoder distinguished all six, with separate scores for every seed.
Across 46 development prompt and exact-answer contexts, 9 of 31,343
unequal-utility pairs had identical legacy features, compared with zero
for the new encoder. All 6,390 changed slot renamings of 355 historical
CALL examples changed the legacy vector and score for each seed. None
changed the operand-aware vector or score.

The table reports percentages in seed order 13, 37, 73 with half credit
for ties. The first row averages within-prompt historical utility ranking.
The remaining rows compare a supplied development target against a
single typed, behaviorally distinguishable edit. The dependency subset
switches between a leaf and a derived input. Port counts partition the
edge rows. All CALL graphs are excluded from the behavioral pairs.

| Selection | Pairs per seed | V13 refit | Operand-aware |
|---|---:|---|---|
| Historical utility by prompt | varies by prompt | 44.8 / 41.9 / 45.3 | 59.7 / 45.3 / 43.0 |
| Output arithmetic operator | 26 | 30.8 / 15.4 / 38.5 | 19.2 / 30.8 / 42.3 |
| Ordered operand swap | 43 | 36.0 / 36.0 / 54.7 | 41.9 / 53.5 / 51.2 |
| One edge | 402 | 50.4 / 47.9 / 48.4 | 77.9 / 65.9 / 74.6 |
| First port | 139 | 51.1 / 43.9 / 45.3 | 86.3 / 72.7 / 81.3 |
| Second port | 199 | 50.0 / 50.0 / 50.0 | 79.9 / 61.3 / 81.4 |
| Third port | 64 | 50.0 / 50.0 / 50.0 | 53.1 / 65.6 / 39.1 |
| Leaf versus derived dependency | 154 | 55.8 / 50.0 / 44.2 | 82.5 / 68.8 / 79.9 |

The old graph summary measures first-argument edge span. All 263 changes
to ports two or three were invisible to it. Removing these ties helped
on average. The three seeds still averaged below chance on arithmetic
operator substitution and operand swaps. Multiple pairs share targets
and many alternatives could leave unused rows, so a structural preference
alone can improve some comparisons. The [protocol](PROTOCOL.md) treats
these measures as diagnostics. Only independent task execution under a
matched budget tests discovery.

## Reproduction on Linux

From the repository root, restore historical V10–12 evidence into each
experiment's `.runs/evidence`. Training needs Python 3.10 or later, NumPy,
SafeTensors and clang or a compiler selected with `CC`. The output directory
can be separate from the source checkout. The training command runs the
portable C test, compares against the original V13 extractor, trains all
models, verifies the SafeTensors round trip, compiles the new header and
runs the diagnostics.

```bash
pkg=experiments.native_modality_v14.guidance
out=experiments/native_modality_v14/.runs/learning
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m "$pkg.train" --historical experiments --out "$out"
cmp "$out/weights.h" experiments/native_modality_v14/guidance/weights.h
```

The output includes `training.json`, `row-digests.json`, `diagnostics.json`,
`weights.h` and `policy.safetensors`. The latter stores four tensors whose
leading dimension selects, in order, the three legacy models followed by
the three operand-aware models. Header SHA-256 is
`815a6981638077fd8e0af6bf91e9ea94cf42ac5f29e2eb1bd1b935d55b8d8d91`.
SafeTensors SHA-256 is
`9310b4eff18ec55684fdb58566ae9120c39acc3b65d56fb2c358b8f3632b5acd`.
Floating-point training can vary with CPU and BLAS dispatch. Use the
recorded header for replay of the released policies.

To compare the archived tensors directly against the checked-in header
and recheck excluded row digests without refitting, use Python's standard
library with the restored V14 evidence.

```bash
python -m "$pkg.verify" --evidence experiments/native_modality_v14/.runs/evidence/guidance
```

With the direct guest ELF in `$image`, run the [historical capture and
readout](readout.py). The capture command needs QEMU and Python's standard
library. The second command reads those transcripts and compiles the same
C policy for Linux. It validates transmitted scores after the guest's
1024× integer conversion, selected indices and parent ranks, records how
often a previous selected edit becomes a parent and compares fixed order,
prompt permutation and feedback permutation on identical queues.
These last three choices are offline counterfactuals. The host never
returns a choice to the live guest.

```bash
python -m "$pkg.readout" --image "$image" --traces "$out/traces"
python -m "$pkg.readout" --traces "$out/traces" --out "$out/readout.json"
```
