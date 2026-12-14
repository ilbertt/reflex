# Counterexample-conditioned numerical correction

Run random-tensor checks on Boat with PyTorch, safetensors, the v19 live producer module, and a C compiler. Fit and apply the neural scorer on RunPod. Copy the verified pairs, the VM library compiled on Boat and the combined seed 19 predictions there first.

```bash
OMP_NUM_THREADS=1 python3 -m unittest -v experiments.native_modality_v19.test_correct

python -m experiments.native_modality_v19.correct \
  --pairs /root/pairs.json --models /root/run/models --vm /root/machine.so \
  --out /root/run/repairs
```

The models root must contain combined-19/predictions.json and, for fitting, combined-19/train_predictions.json from the separate train-only generation pass. For a fresh inference check use the root of a new combined-19 generation, a new output directory and append `--reload /root/run/repairs`. Preserve all output files outside ordinary Git.

## Supervised trajectories

The training filter excludes all development and test rows. Input graphs use the same local numbering as the producer learner. For each train graph, draw from the first 24 [mutations](MUTATIONS.md) using seed 19, rotating priority toward less represented issue types. Retain up to four distinct categories per graph with visible behavioral changes and usable negatives. Execute the inverse graph on the three visible and 40 private **training** cases and require correct status, result, state and memory. Use the inverse and up to 12 alternative legal edits as a training option set. Trace equivalence is decided by these finite checks.

The other source is the combined model's actual train proposals, including failures. Score each on training cases. For the first visible failure per request try up to 32 label-free legal edits. Include directly verified one-site repairs of other failures where available. Training can use the single changed row or operand from the verified training witness. Never apply a reference continuation during autonomous generation. For whole-graph reranking, compare the first failed seed with sampled graphs and a verified training graph. A wrong candidate indistinguishable on all public examples supplies no usable counterexample. Retain it in the failure log. Real single-site rescues, full-program replacement examples and synthetic inversions have separate counts.

A single shared ranker consumes numerical features derived from the human request, three input/effect records, and a candidate change. Features include hashed request words, signed magnitudes, fault classes, state and memory mismatches, operation counts, edit location and local operand differences. No family ID, textual answer, generator category, hidden test case or test implementation enters generation. The network produces one score per numerical option. The objective maximizes total probability of any verified alternative in each list. The network has two GELU hidden layers of 128 and 64 units. AdamW runs 400 steps at batch size up to 16, cosine learning rate from 0.003 to 0.0004 and norm clipping at one. Use the final checkpoint and verify its parameter bytes on reload.

## Evaluation

Every arm begins with the same combined seed 19 greedy candidate. Missing termination remains an invalid attempt. Empty public results indicate invalid construction. Each emitted candidate can invoke the bounded checked VM only on the same three examples. A public survivor ends selection. The limit is four total proposals and a two-second request clock including the cached generator's recorded decoding charge. The initial candidate remains visible even if it exceeds the budget. The independent judge applies elapsed-time exclusions. Candidate seconds exclude VM checks. The output also preserves screening duration, actual public calls, model passes and the reason for stopping.

* **learned** chooses one numerical edit with the highest neural score. The legality mask enumerates up to 32 single-command options without executing them. Parent selection favors the best visible effects. A committed numerical command acts on a private copy. No usable option means abstention.
* **feedback** reranks the remaining sampled outputs of the prior generator using the latest observed failure. All sampled generation passes and timing are charged up front on the first rerank. This is feedback-conditioned selection among fixed proposals. It does not resample the transformer with a new prompt.
* **hybrid** uses a learned edit, then takes the first unseen edit in the deterministic menu order from the best visible parent.
* **memory** ranks up to four nearest verified training programs using the initial counterexample. It may edit the resulting candidate or the greedy graph. No other arm receives this bank.

The independent deterministic search and unguided regeneration controls are outside this module. The correction policy ranks structurally enumerated commands. It cannot invent unrestricted edits or recover from every malformed graph. The executor supplies exact integer and memory behavior. A model hook records numerical batch sizes and scalar score counts at inference. The scorer loads no language model and invokes no text interpreter. Final success and accepted errors require independent rescoring on Boat.

## Evidence

* `trajectories.json` contains training failures, origins, visible observations, verified positive programs or commands, alternative counts and original proposal indices. The linked predictions recover omitted raw candidate details.
* `correction.safetensors` and `metrics.json` preserve parameters, counts, timing, checkpoint hash, losses, feature width and evaluation budget data.
* `learned.json`, `feedback.json`, `hybrid.json` and `memory.json` retain the 56 development and final requests with proposals, ancestry and public observations. No private test labels appear in these files.
