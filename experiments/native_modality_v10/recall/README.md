# Reusing a live computation across different wordings

This secondary comparison tests an explicitly primed slot. The setup supplies an ordinary language anchor, generates a program using the selected foundation model and invokes the object on a numerical test input. The probe then asks for either the same function or a different one. The cold primary panel has no primed slot. A primed recall rate does not estimate normal user traffic.

A 32-dimensional FP32 signature is fitted from the frozen compact controller's 1,154 language features. The 176 original support examples provide training-only equivalence families, with equal total weight per family. A single ridge fit uses regularization 0.02 and fixed seed-510 orthonormal code targets. Deployment loads the 147,844-byte projection, bias and scalar cutoff. The model exports neither a phrase table nor executable programs. It compares normalized signatures. Storage per remembered signature is 128 bytes, separately from the executable, revision, dependency information and ordered integer mentions. A successful prior invocation serves as an operational precondition. It does not certify intended semantics.

All anchors are explicit experimental setup, chosen with the offline goal labels. Positive and negative labels were checked separately with the functional oracle. Negative anchors preferentially match the ordered explicit integers. The tested single-slot rule checks completed use of the object, dependency context, unchanged revision, integer-vector equality and the calibrated cosine. An unavailable or failed anchor falls back to the original hierarchy. The C encoder/signature/cutoff and C foundation decoder independently reproduced all 160 offline pair decisions and numerical anchor emissions; worst cosine difference versus the Python language features was 2.4e-7.

| Primed single-slot measurement | Development | Held |
|---|---:|---:|
| Anchor/query pair attempts | 96 | 64 |
| Same-goal pair attempts | 48 | 32 |
| Pairs with an operational object and matching integer vector | 78 | 34 |
| Eligible same-goal pairs | 40 | 19 |
| Accepted matches | 5 | 2 |
| Wrong-goal retrievals among accepted | 0 | 0 |
| Recalled programs meeting the query's full functional tests | 5 | 2 |
| Correct final behavior with fallback, no recall | 6 | 2 |
| Correct final behavior with recall and fallback | 10 | 4 |
| Best possible choice between the actual eligible object and fallback | 43 | 17 |

The development-selected threshold was **0.6031879783**. On the 64 held pair attempts, two correct semantic hits avoided two of 64 otherwise necessary foundation calls after priming. Exact text matching had zero hits. Fifteen eligible different-goal pairs gave zero observed false accepts, a small denominator. Four of the 19 eligible same-goal anchors were operationally valid but semantically incorrect for the query. The two accepted objects computed the intended product and the transformed result of a previously generated slot-zero operation. Both improved on the fallback. No new or synthesized verified object is inferred from a missing slot. The cost of the initial generation and successful invocation belongs to priming.

Raw records contain the setup and query text, true relationship, actual generated numerical graph, compatibility, cosine, selected behavior, fallback and verdict. The 58 anchor feature rows are included for fast offline replay; a fresh run recomputes Qwen from the original text. From the repository root, with the restored v10 evidence directory assigned to DATA:

```bash
python -m experiments.native_modality_v10.recall.study \
  --root "$DATA/learn" --out "$DATA/recall" --replay
python -m experiments.native_modality_v10.recall.audit \
  --root "$DATA/learn" --recall "$DATA/recall" --compact "$DATA/compact"
```

For a fresh refit and fresh anchor inference, remove `--replay`, supply a new output directory, `--lib` pointing to the verified native v9 Qwen library and `--base` pointing to the restored v7 selected compact adapter directory. The verification harness reads labels only offline. [Frozen secondary design](PROTOCOL.md)

## Physical execution inside the emulated guest

The final QEMU image reproduced every one of the 64 anchor programs, routes and full functional verdicts. Each trial began with an empty workspace. The driver generated a slot-zero callee from human text when needed, generated the anchor from human text with Qwen, attempted an actual CPL3 (2,3) invocation, and then submitted the different human query to the semantic-memory route. A recall preserved the exact compiled revision and LAST; a failed change preserved the previous revision and state. Four further scalar or collection probes were run whenever an executable remained. All 192 returned values/statuses agreed with the independent evaluator of the installed object. Every failed attempt and subsequent execution is retained.

The two cache hits took 14.42 ms median serial wall time. The measured median 12.83 ms compact stage includes lazy generation of the anchor's signature and encoding of the new wording. Computing the new signature, checking cosine and copying the existing numerical rows took another 0.145 ms. A later direct invocation of those objects took 5.50 microseconds median in the guest. The median priming request across all trials was 5.62 seconds. The 62 fallback model calls after priming and the initial foundation generations are distinct costs. Timings use TCG on the Mac; the three isolated QEMU processes shared the host.

To repeat all 64 cases from restored evidence, run:

```bash
python -m experiments.native_modality_v10.recall.guest --image "$IMAGE" \
  --recall "$DATA/recall" --out /tmp/recall-v10-live --jobs 3
```

Add `--quick` to recheck the two observed semantic hits and eight fixed-stride positive/negative controls. The 64-case study drives the published guest entirely through human lines, ordinary slot selection, route selection and numerical execution requests. Neither generated programs nor signatures enter the guest from the host.
