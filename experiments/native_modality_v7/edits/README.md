# Revising an installed lifecycle graph

A short edit leaves important information unstated. For example, changing a batching deadline says nothing about the old resource gate or the events the device already subscribes to. The preregistered study applied identical short requests to pairs of installed graphs at the same revision. One graph in each pair used permuted node indices. Every pair had different event subscriptions.

| Outcome | Seed 42 | Seed 91 | Seed 137 |
| --- | ---: | ---: | ---: |
| Editor correct on both priors, supported wording | 21/21 | 21/21 | 21/21 |
| Editor correct on both priors, independently worded | 5/21 | 3/21 | 6/21 |
| Frozen whole-program readout correct on both priors | 0/42 | 0/42 | 0/42 |
| Individually correct edited programs | 52/84 | 48/84 | 54/84 |
| Editor produced valid revisions | 72/84 | 72/84 | 70/84 |
| Whole-program readout produced valid revisions | 60/84 | 60/84 | 56/84 |
| Whole-program readout correct on individual priors | 0/84 | 0/84 | 0/84 |

The structural readout identified all three constant addresses on all 84 old graphs in each seed; each canonical and permuted prior stratum yielded the same exact counts. Wording determined which addresses should actually change. In one independent request, seed 42 selected the intended class, batching and deadline nodes but assigned 47 ms to both time values instead of 29 and 47. The archive contains all 504 case records and their first counterexamples. Each arm checked 82,320 decisions per seed against an independent oracle. The held temporal numbers were absent from training. Three of the supported preference-only test strings also occurred during training. All 21 independent test strings were absent.

The frozen whole-program comparator sees only the prompt and the revision number. It produces the same stream on both priors, which cannot satisfy two different retained event subscriptions. The editor sees the graph and also receives additional supervised partial-edit training. This comparison establishes the behavior of the combined design. It does not isolate a causal effect of graph access from training or estimate general language reliability.

## Computation

A fitted prompt head selects among three supervised edit roles, preferred class, batch age and maximum delay. Another head predicts the class, and two literal-pointer readouts use the existing generic number/unit bank. A learned structural readout separately scores each installed CONST from numerical def-use features. It sees downstream opcodes, operand positions, sibling field types and second-hop consumers. It receives neither literal values nor node indices during scoring. After selection, it obtains the actual address from the corresponding installed constant handle. No fixed program cell is assigned a deployment-time role. The training fixtures identify the roles in one canonical generator and remap those supervised labels through every topological permutation. Initial policies in both the panel and live demo are offline-generated members of that graph family.

The editor emits `[8,current_revision]`, one to three `[9,const_handle,new_i32]` operations, and `[10]`. A controller materializes these numerical replacements into a conventional v7 transaction from the observed installed program. It checks revision, handles, duplicates, types and bounds and preserves untouched nodes, output references and bound events. The real lifecycle device, or the guest for its live test, then revalidates the full numerical program. The edit-list codec lives in the controller. In QEMU the controller uses its mirror of acknowledged guest transactions because this guest has no operation to dump the full installed graph. A new controller would need that mirror or a graph-inspection extension. This editor changes constants in the supplied graph family. Broader edits to subscriptions, computation topology, and arbitrary graph families remain untested.

The preregistered live case installed a shuffled policy, then requested indexing preference, 19 ms batching and a 73 ms deadline. Fresh inference returned handles 5, 15 and 3. The guest advanced to revision 2 and matched all 36 independent oracle probes. The live path blocks text codecs, subprocess creation and offline fixture functions while the edit is emitted, materialized and delivered over the binary UART. Four malformed or stale edit-list cases are rejected.

## Reproduce

From the repository root, with the restored v7 research archive at the path below:

```bash
pkg=experiments.native_modality_v7.edits.study
ev=experiments/native_modality_v7/.runs/evidence
python -m "$pkg" replay --out "$ev/edits" --models "$ev/learning" --image "$ev/guest/reflex-v7.elf"
```

For a separate CPU refit, use the same models and image with `fit` then `evaluate` and a new `--out` directory. Each exported `editor.safetensors` includes the frozen language weights and fitted readouts. Raw records include complete prior graphs, computed numerical replacements, transactions, receipts and the oracle's first failure. The seed 42 live guest record also contains all 36 field vectors and responses.
