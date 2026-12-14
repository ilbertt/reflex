# Live producer attention · experiment design

## Boundary

The decoder reads frozen token features of the user's request. It returns numerical G18 rows. No prompt examples, text answers, program library, execution labels, reference actions or public outcomes enter free generation. Source strings exist only in the offline text experiment. The graph compiler and checked integer executor remain the authorities on admission and behavior. Treat every output as untrusted.

The common model is the v18 128-channel shifted GRU with request-token attention. The stock Qwen2.5 0.5B revision, tokenizer, safe loading options, text prompt contract and greedy 220-token text cap are inherited from v18. Cache the same request states for all pretrained arms within a run. Keep pretrained parameters frozen throughout. The scratch control uses the same tokenizer and model configuration with randomized frozen weights. This compares the information available to identical readouts. It cannot establish that a loss from the scratch control is specifically a loss of reasoning ability.

## Arms

| Arm | Changes |
| --- | --- |
| v18 | Refit the v18 direct numerical decoder on the new examples with the shared optimizer budget. |
| categorical | Allocate producer names in definition order. Mask value choices to the visible compatible producer handles. Predict a categorical handle. |
| pointer | Use attention over actual producer objects in place of handle logits for value inputs. |
| layout | Mix canonical and verified alternative layouts in pointer training. |
| effect | Add auxiliary execution labels to pointer training on the original layouts. |
| combined | Use both layout augmentation and execution supervision. |
| scratch | Same combined head, randomly initialized backbone. |
| reduced | Combined training restricted to 32 distinct structures to test structural diversity. |

Only the latter seven use the mechanical allocator. The graph itself determines producer scope. An instruction may reference preceding local definitions and block parameters. A typed argument vector passes values across an edge. A use never sees definitions from its own or a later row. Categorical and pointer heads receive the same type and scope constraint. The pointer keys incorporate the producer's representation and operation, without absolute handle embeddings. Each query depends on the selected operation, input port and decoder state. Unassigned targets remain observable as unresolved references. Neither the mask nor the allocator chooses conditions, branch connectivity or the algorithm. Traps, stale references and invalid final graphs still fail.

The observation API exposes current function and block, visible values, producer indices, exact kind, source ports, dependencies, storage identity when known, callable declarations, ordered incoming arguments and unresolved references. Materialized G18 identifiers survive the model-to-machine boundary. Repeat greedy generation with a seeded allocator permutation of actual handles. Score both the resulting executions and graph identity modulo the renaming. Equivalent-layout augmentation can also change order. Handle invariance by construction does not demonstrate generalization to a different control-flow family.

## Frozen protocol

* Pilot uses the four shortest training graphs with distinct opcode sequences, 180 optimizer steps and the pointer arm. Confirm greedy reproduction up to mechanical renaming, termination and unchanged stock outputs before scaling.
* Full uses 400 AdamW updates per arm, batches of at most 16, cosine decay from 0.0025 to 0.0004, gradient clipping at one and final checkpoint only. Compare the same seeded training draws wherever the dataset is identical. Record actual parameter counts and durations. No checkpoint is selected by test accuracy.
* The equivalent-layout arms mix one verified variant per training item with the original. Apply original action-indexed effect labels only to original layouts. The auxiliary effect classifier has 32 classes and ignores positions marked −1. Its diagnostics use aligned prefixes separately after free generation. Prediction of an effect has no runtime authority.
* Seed 19 covers all arms. Seeds 29 and 39 replicate pointer, combined and scratch. The pilot and seed 19 run text before and after the numerical phase. Reject a change in text. Text is a regression control and is never substituted for a failed graph.
* Four attempts per request, one greedy then three stochastic draws from the four highest scores at temperature 0.8. Each attempt can emit at most 96 six-word actions plus a stop. A missing stop fails. No retry beyond this cap. Timing and forward-pass counts are retained for independent budget analysis.
* Evaluate dev and test IDs, keeping cohorts separate. In a separate training-only pass the combined arm produces candidates for model-error correction training. Only the training split can contribute to the repair fit. Probabilities and exact row matches are secondary diagnostics. Hidden functional scoring happens on Boat.

## File interfaces and commands

The pairs input is the v18-compatible JSON array of records with id, split, request, actions and separately scored cases. Layouts map training IDs to alternative action arrays. Effects map IDs to per-action class IDs 0–31 or −1. JSON files are offline research records.

On Boat, the random-tensor tests use the same Python environment as v18. On RunPod, use the CUDA environment from the [v18 learning study](../native_modality_v18/LEARN.md). Run each stage from the repository root with the exported file paths.

```bash
python -m unittest experiments.native_modality_v19.test_learn

p=experiments.native_modality_v19.learn
args=(--pairs "$PAIRS" --layouts "$LAYOUTS" --effects "$EFFECTS")
python -m "$p" "${args[@]}" --stage pilot --seed 19 --out "$PILOT"
python -m "$p" "${args[@]}" --stage full --seed 19 --out "$OUT" \
  --arms v18 categorical pointer layout effect combined scratch reduced
for s in 29 39; do
  python -m "$p" "${args[@]}" --stage full --seed "$s" --out "$OUT" \
    --arms pointer combined scratch
done
python -m "$p" "${args[@]}" --stage full --seed 19 --out "$FRESH" \
  --reload "$OUT/combined-19"
```

Each ARM-SEED folder contains adapter.safetensors, metrics.json and predictions.json. The latter is an array keyed by id. Each candidate contains actions, stopped, passes and seconds. Aligned teacher and teacher_op rows and the permuted greedy result are separate diagnostics. The combined-19 folder additionally supplies train_predictions.json. The stock-19 folder keeps before, after and durations in predictions.json. Use separate roots for pilot, full and fresh generation. The fresh pass reloads the exported readout and reconstructs request features independently. It does not update any model weights.

These are planned conditions. Consult the final report for measurements, departures from the plan and the status of each verification gate.

## Implementation notes

* `live.observations(rows)` is a public draft inspector. It returns compiler errors and unresolved targets alongside object, edge and port metadata. A parameter region can stand for several incoming identities. Only the exact VM resolves path-dependent aliases. `Scope` maintains the smaller, streaming visibility table used during inference. The readout consumes producer keys and type masks from that table. It does not consume all inspector metadata.
* For live training, `number` names definitions by local ordinal and names blocks and functions by first mention, preserving entry zero. The categorical decoder predicts external source names under the same mask as the pointer decoder. The pointer decoder instead queries a 32-channel key for each live producer. The key combines the producer's prior recurrent context, its full normalized row and its kind. The three port queries share the current operation and prefix. They are conditionally masked by type, without autoregression among simultaneous inputs. CALL and edge argument signature checking remains in the final validator. During permutation tests, lookup, selection and emission all use the real permuted table. The pointer decoder translates each selected handle back to its producer ordinal before updating its recurrent context. Label renaming alone therefore disappears from normalized training inputs. Ordering changes can still affect training.
* Imitation uses operation cross entropy plus twice the mean field cross entropy, excluding mechanically assigned destinations from live losses. For effect arms add 0.25 times the mean observed class loss. These labels describe the union of observed transition flags on the supplied probes. The effect head predicts from a reference prefix before the corresponding action. It receives no execution answer at test time. Its accuracy cannot certify that a free program implements any example.
* Generation runs one batch across requests per attempt. Seconds are the synchronized batch elapsed time divided by the number of requests. Passes count each active trajectory's decisions through stop or rejection. Reported decoder rollout seconds additionally include the independent greedy handle perturbation for live arms. Shared prefill, fitting, aligned probes, training-error proposals and textual control times have separate scopes. The correction fit uses no development or test trajectories.
* The replay mode verifies the paired-data hash and adapter digest before inference. It writes metrics and fresh predictions only. Compare actions, termination and execution separately from timing. All measurements and final tests are recorded by the infrastructure owner.
