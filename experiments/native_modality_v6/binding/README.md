# Numerical event binding

These experiments use the v5 interpreter to isolate event selection before the v6 real-process pool comparison. The normal predictor receives a request and a scoped numerical catalog. Executable verification, resource checks and dispatch remain in the device.

A catalog query `[100]` returns length-prefixed integer rows for seven permitted event types and four unauthorized sources, executable objects and request-scoped literal occurrences. Event and object handles are stable for the lifetime of the binding scope. Handle identity by itself confers no cross-world authority. Typed registration uses `[101, event_handle, handler_handle, handler_revision]`. The selected handler must accept an event and return void. Exact constant transport uses `[102, integer_handle]` and appends the specified immutable integer to the current dataflow draft. Runtime matching uses numbers, capability and signature. It never uses the contents of the user's language to select a handler.

The optional eight-word registration form adds `condition_handle, condition_revision, wrapper_slot, 0`. In an open transaction it installs a fresh verified numerical wrapper that calls the selected EVENT→BOOL object on its input and conditionally calls the selected EVENT→VOID object. The predicate controls whether the body runs after the subscribed event. The wrapper pins both versions. A missing grant, wrong type, stale revision, occupied wrapper or failed installation prevents commit. This extension also supports testing a trained explicit-reference selector with two competing conditions. Its third-operand probe is an additional CPU-only diagnostic.

## Comparisons

- The original-checkpoint audit replays 516 v5 decisions. For unordered registrations, changing a single field preserves the alignment of the fields left untouched. On the v5 typed seed-42 model, replacing event type alone recovered all eight former cross-capability failures. Replacing the handler, revision, threshold, condition operands, dependency edges or operation order alone recovered none.
- The whole-program study uses 280 verified support rows, including 112 single-subscription lessons, and initializes from the seed-matched v5 factored inline decoder. It compares a shared packet head, independent event/handler heads, and typed candidate pointers. All predict the executable bodies. Training uses the same cases and optimizer updates. All model allocations are matched, while active parameters differ. The first fixed screen includes eight independently worded prompts under two cutoffs and three layouts (48 trials). The measured source/wake pairs never enter training, even under another cutoff. Numeric literal transport and generating the correct guard graph are separate operations.
- The explicit reference control issues two live event handles and two compatible executable handles per request. Across seeds, all 132 supported-wording requests worked with new numbers and 16 of 24 worked in six independently written forms. This narrower comparison places event binding on the same footing as v3's exact integer-copy task. It does not show comparable reliability on ordinary semantic intent.
- The counterbalanced role study holds out four additional queue/service pairs. It fits on 288 paired requests and 144 single-role requests, varying sources, service triggers and wording order independently. Role annotations are used only during optimization. All arms operate on whole language at inference. The new primary panel has 16 Kimi wordings and 48 unfamiliar layouts. Four forms which inadvertently specified two jobs were corrected to one job before fitting. The four implicitly identified event types and every distractor remain unchanged. The fixed source/service bodies and their dependencies are recovered from an independently checked training-only neural donor per seed; no stored v5 registration is imported. A notification of any kind can carry the current image handle in this bounded fixture. CPU load, memory and jobs in this specific inherited benchmark are simulated. The separate v6 pool supplies the real-worker evidence. [Frozen role design](GROUNDING.md)

## Commands

From the repository root and with the v5 public evidence restored, use the following module entry points in a tmux session. Each output directory belongs outside ordinary Git.

```bash
v5=experiments/native_modality_v5/.runs/evidence
python -m experiments.native_modality_v6.binding.study --v5 "$v5" --out "$OUT/binding" --device cuda --stage fit
python -m experiments.native_modality_v6.binding.study --v5 "$v5" --out "$OUT/binding" --device cuda --stage evaluate
python -m experiments.native_modality_v6.binding.study --v5 "$v5" --out "$OUT/binding" --device cuda --stage baselines
python -m experiments.native_modality_v6.binding.exact --out "$OUT/exact-binding" --device cuda
python -m experiments.native_modality_v6.binding.ground --v5 "$v5" --out "$OUT/grounding" --device cuda
```

CPU verification replays every saved registration, device response and resulting event outcome, and independently regenerates neural actions. The field audit measures source, handler, SSA operand, threshold and ordering errors. It evaluates validation cases separately and tests transplanting the newly predicted registrations onto archived v5 bodies without supplying a correct body.

```bash
python -m experiments.native_modality_v6.binding.legacy --v5 "$v5" --out "$OUT/binding-legacy" --check
python -m experiments.native_modality_v6.binding.replay --out "$OUT/binding" --v5 "$v5" --metrics /tmp/v6-binding-replay.json
python -m experiments.native_modality_v6.binding.analysis --out "$OUT/binding" --v5 "$v5" --metrics /tmp/v6-binding-fields.json
python -m experiments.native_modality_v6.binding.exact --out "$OUT/exact-binding" --device cpu --replay
python -m experiments.native_modality_v6.binding.guard_probe --out "$OUT/exact-binding" --metrics /tmp/v6-guard.json
python -m experiments.native_modality_v6.binding.ground --v5 "$v5" --out "$OUT/grounding" --device cpu --replay --metrics /tmp/v6-grounding.json
```

## Annotated corpus

The release file `corpus/event-training.json.gz` contains every binding task and split, full request, typed numerical catalog, teacher packet, role/operand annotation where available, verified execution receipt and donor dependency closure. Per-layout fixture digests reference the deterministic public v5/v6 scenario builders. This avoids repeating file buffers in each representation. It covers 399 whole-program examples, 924 explicit-reference examples and 528 counterbalanced examples; the last group was independently verified for each of the three donors. The corpus is 641,189 bytes with SHA-256 `e334ac7c2b17c9c3710e4101a75cdb1fd743e8e3fbfe0851297ca00ac585bedd`. [Full receipt and donor provenance](corpus-receipt.json)

To restore and audit the published event corpus, first hydrate the v6 and v5 evidence as described in the experiment README. From the repository root:

```bash
python -m experiments.native_modality_v6.binding.corpus \
  --v5 experiments/native_modality_v5/.runs/evidence \
  --out experiments/native_modality_v6/.runs/evidence/corpus/event-training.json.gz \
  --receipt experiments/native_modality_v6/binding/corpus-receipt.json --check
```

Omit `--check` and supply new output and receipt paths to build a standalone copy from source.
