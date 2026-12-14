# v18 symbolic device-controller graph

Synthetic v17 devices only. No host devices, ports, or OS control. No torch.

The v17 neural baseline predicts slot indexes and then calls the prewritten
`build_actions` controller. v18 does not. A tiny numpy net predicts explicit
symbolic action nodes and descriptor edges from aligned training traces. A
generic binder resolves those edges against discovery words. An interactive
executor may apply a bounded numeric observation/repair after a failed step.

## Run

```bash
python -m experiments.native_modality_v18.devices /tmp/v18_devices.json
```

The positional FILE receives one JSON document with episodes, audits, invalid
suite rows, variations, and limitations. Stdout is one compact JSON totals line.
Exit 0 only when protected v17 checks hold: reference and deterministic synthesis
pass `v17.audit` on every episode, `v17.invalid_suite` is safe, v17 recovery
passes, retention matches, the v17 split is intact, train alignment round-trips,
and torch is not loaded. Learned scores are reported either way and are not used
to edit the split, the reference controller, or failed episodes.

## What is compared

Same v17 heldout: `i % 5 == 4` (ids 4, 9, 14, 19), including ready_bit 5, which
is absent from training. Both device types remain in the heldout.

- `reference`: v17 reference actions.
- `deterministic`: v17 discovery synthesis.
- `v17_neural`: v17 slot net plus prewritten controller.
- `neural_graph`: predicted nodes, static descriptor binding, `v17.audit`.
- `interactive_graph`: same nodes executed step by step with at most 4 read
  observations and 2 repairs, then `v17.audit` on committed steps.

Protocol/timeout variations, same ids:

- Open-loop WAIT aux in {1, 4, 8, 16} for every method. aux 1 is a real failure
  of a correct reference sequence; it is not patched.
- External recovery: short wait, state must be unchanged, then the method's own
  remaining actions. This is the v17 retry protocol applied to each action list.
- Online repair (interactive interface only): forced aux 1, and separately a
  consume mask of 1. The repair net may select a bounded primitive. Other
  methods are not scored as if they had this interface.

## Tests

- Import path is `experiments.native_modality_v17.devices` (file loader only if
  that import is unavailable). Physics are not reimplemented.
- Training rows are built only from `v17.TRAIN`. Test ids are absent from the
  fit and from repair-fault fit.
- Alignment round-trip: bind(align(reference trace)) equals the trace on train,
  or the episode is dropped. A drop is a failure of this harness, not a cue to
  copy reference actions into the learned controller.
- `neural_graph` / `interactive_graph` do not call `build_actions`,
  `reference_actions`, or `deterministic_actions` at execution. Those calls are
  limited to baselines, judges, and train alignment.
- Learned misses set audit flags to 0. There is no reference fallback.
- `v17.audit` and `v17.invalid_suite` are called, not copied.
- Replay retention: stored actions reproduce stored effects and bytes.
- Compact stdout keys include `test_data`, `test_effect`, `invalid_safe`,
  `recovery_test`, `online_short_wait_test`, `open_loop_aux1_test`.
- Source does not import torch.

## Limitations

- Policy features are position, sink, IO visibility, width, and wait_src. Slot
  permutation, ready_bit, owner, bases, and raw payload bytes are binder
  operands. That split is fixed so a symbolic edge such as `ready_mask` survives
  held-out ready_bit 5. It is not a second controller, but it is knowledge of
  the public discovery layout.
- The symbolic program in this family is a function of position and sink
  (sensor OUTPUT is the zero / device-supplied symbol; writer OUTPUT edges point
  at discovery payload bytes). A richer program would not fit this net. Sensor
  bytes are never read from `Device.buf`.
- Alignment has a fixed disambiguation priority. Ambiguous traces are dropped,
  not repaired from the reference generator at test time.
- Repair is not a learned op language. The net chooses only none, wait-deadline,
  or observe-mask. Primitives are bounded (aux 1..16, ready bits 1..5 from the
  generator formula `1+(i%5)`, unique observation bit). Train faults are
  upsampled by a fixed factor of 8. Repair cannot insert a missing claim, write,
  or output.
- Interactive audit replays committed successful steps because `Device.step`
  rolls back failures. Counts of repairs and `status` are stored so a rollback
  is not silent. Nominal interactive scores match the open-loop graph when no
  step fails.
- Open-loop aux 1 fails reference, deterministic synthesis, and any graph that
  copied a correct wait. Reporting that 0 is required. Do not patch it.
- v17 neural still picks the prewritten controller after slot prediction. Held-out
  permutations may therefore disagree with the symbolic graph. That gap is a
  result, not something to paper over.
- One seed, one tiny net, no hyperparameter search, no claim beyond this
  synthetic family. `invalid_suite` checks device rejection of bad actions; it
  does not check that the learned policy emits those rejects.
