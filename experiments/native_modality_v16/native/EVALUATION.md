# Numerical readout comparison

Run from the root of the integrated checkout on Boat with a C11 compiler, Python 3.11+ and NumPy.

```sh
python3 -m experiments.native_modality_v16.native.evaluate "$FEATURE_ROOT" "$OUT"
```

FEATURE_ROOT contains small/ and coder/ subdirectories saved by study/infer.py. The scorer checks model identities, revisions, the exact concatenated request and fragment order, feature digests, matrix dimensions, finite coordinates and unit norms. It reads no generated code. The optional text diagnostic has its own evaluator. The C bridge calls the same compact readout and numerical lowering functions used by the guest. The full model embedding experiments use cached RunPod vectors. Their readout is an offline transfer pilot.

## Comparisons

* **v15.** Run the original p15_both policy and select its highest-scoring plan. Execute its checked arithmetic by direct numerical projection onto R16 with X as each item, Y zero, KEY one, accumulator zero and no persistent write. This measures a constrained transfer of v15's policy. It does not rerun v15's installation dialogue.
* **Lexical.** Each exact, word-bounded fragment contributes one vote to its class. No stemming or hand-added synonyms.
* **Compact.** Score all four scan axes with the unchanged guest logits. Check that the first tuple agrees with the separate guest argmax call. The parity call is diagnostic overhead. Pass counts denote distinct requests scored.
* **Small and coder.** For each axis subtract its pooled fragment mean from the request and from each class centroid. Unit-normalize both differences, take their inner product, then round to millionths. Requests and their examples never enter a centroid. These are frozen embedding probes with independent attribute supervision. Neither model emits unrestricted instruction streams.

The shared scan compiler takes a Cartesian product of four reductions, five predicates, three value transformations and two state settings. Sum the four selected scores and break ties lexicographically by the numerical tuple. Keep up to eight choices without merging semantically equivalent programs. This exposes representational redundancy as part of the coverage measurement. The score for the unrelated priority head never contributes to a scan.

## Admission and verification

Top1 measures the raw unverified prediction. It makes no user queries and must not be interpreted as a safe deployment policy. Guarded tests only the highest-ranked candidate. Top8 and top8_reuse start with eight. At each step ask for a result and final state on one common example. Remove inconsistent candidates, stop if none survive, otherwise choose the first survivor after three replies. The examples, in order, are [2, −3, 4, 0] at state 5, [9, 0, −12, 7] at −4 and [6, 10, 3, −8, 2] at 11. Use absolute values for byte data. The verifier checks disjointness of visible and hidden input/state pairs.

Top8_reuse links one independently checked helper through CALL and RET. Each helper receives six scalar unit probes through a real call frame before linking. The generated library covers the same transformations as inline lowering. It tests safe substitution and instruction cost. It does not expand the grammar or establish an experience-driven advantage.

All labels are fixed before ranked decisions are privately evaluated. The independent R16 witnesses establish general ABI reachability. Once every controller has committed its selections in memory, the scorer separately screens all 120 scan programs on each goal and reports finite-panel grammar coverage. Each verdict requires 64 correct outputs, correct subsequent state and unchanged input. Only the offline audit can inspect these results. Corrected counts measure wrong first choices rescued by visible examples. Candidate coverage counts requests with at least one successful proposal. The detailed artifact retains first mismatches, candidate order, charged steps, numeric rows and helper bodies. Probe and hidden work are separate. Shared hidden results are memoized for identical tuples. Reported hidden check counts describe the logical test burden per arm.

Compare native-detail.json bytewise and native.json with its timing field removed. The timing field includes archived RunPod feature-batch elapsed times covering requests and fragments, Boat feature loading and prediction, admission and offline scoring. It excludes text generation and guest UI. Feature passes are shared across the admission variants.
