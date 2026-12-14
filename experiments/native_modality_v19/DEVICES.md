# v19 secondary protocol-transfer

Synthetic only. The protected v17 `Device` is wrapped, never reimplemented.
No host devices, ports, sockets, or OS control. No torch. No fitting and no
external inference. Learned scores are not used to edit traces.

v18 already learned symbolic nodes for the v17 register protocol. v19 does not
train another net. It replays those archived nodes, unchanged, on two held-out
state machines that are not slot permutations:

- `challenge_response`: after init and length are written, a challenge must be
  read and `challenge XOR 0xA5` written before the request write is forwarded.
- `completion_ack`: after consume, a completion token must be read and written
  back before any output is forwarded.

Both machines use the same relocated v17 register map (`port_base` and
`mmio_base` plus `0x1000`) so pointer rebinding is observable. The transition
guards are not relabelings of each other: a v17-legal request is rejected by
the challenge machine, and a v17-legal output is rejected by the ACK machine.
The opposite reference sequence fails on the other machine.

## Run

```bash
python -m experiments.native_modality_v19.devices /home/user/base/devices.json /tmp/v19_devices.json
```

The first argument is an archived v18 JSON document. Learned programs are taken
from `neural_graph` episodes (else `interactive_graph`) for v17 held-out ids
`i % 5 == 4`. The second argument is the evidence JSON file. Stdout is one
compact totals line. Exit 0 only when every deterministic check in `checks`
passed. A learned miss stays a miss.

## What is compared

Same held-out ids on both machines. Every action list is replayed through the
envelope. Numerical `out`, `effects`, `codes`, `obs`, and `errors` are stored.
`source_class` separates the producers:

- `reference`: independent edge binder over live discovery words, plus the
  machine's protocol edges. Not invoked when another method fails.
- `learned_rebound`: archived v18 program passed unchanged to
  `v18.nodes_to_actions` with live discovery words. Address shift versus the
  archived concrete actions is symbolic rebinding, not a new prediction.
- `learned_corrected`: same nodes, at most two numeric repairs. A repair may
  replace only WAIT aux with the observed deadline, or CONSUME mask with the
  observed ready bit. It cannot insert a challenge or ACK step.
- `symbolic_deterministic`: fixed node list for that machine. Response and ACK
  values are taken from the live observation just read. This list is not the
  learned program and is not substituted into a failed learned episode.
- `archived_paste`: archived concrete actions with no rebinding. Negative
  control. Expected to miss the relocated window.

Injected WAIT aux 1 and CONSUME mask 1 on the ACK machine check that observation
repair can fix those numbers and still cannot complete the new protocol.
Open-loop aux 1 on the reference is a real timeout; state must match the
pre-wait snapshot, then the reference's own remaining actions may retry. That
retry is not applied to learned traces.

## Tests

- Import path is the protected v17 module plus v18 `nodes_to_actions` only.
  Physics are not copied. `Env.inner` is a `v17.Device`.
- No call to `fit_selector`, `run`, or a neural forward pass in v19.
- Held-out ids and the v17 split are read from v17, not retuned.
- Learned `program` JSON is compared before and after transfer.
- Rebound claim address must sit in the live window and, when the archive has
  concrete actions, differ by exactly `0x1000`.
- Reference and symbolic-deterministic effect/data checks must pass, including
  a second replay. Learned rebound, learned correction, and paste must not.
- Cross-machine reference execution must fail. Challenge response-before-request
  and ACK-after-consume order must differ, and the action bags must differ.
- Rejection rows cover owner, range, width, mask, bound, foreign protocol
  address, request-before-response, and output-before-ACK. Failures must leave
  the envelope snapshot unchanged.
- v17 `invalid_suite`, `recovery_suite`, and `audit` of an unwrapped relocated
  device are called, not copied.
- `torch` must be absent from `sys.modules`.

## Limitations

- The envelope can add guards and synthetic protocol integers `0x40/0x44` and
  `0x50/0x54`. It cannot give v17 new register physics. Payload, IRQ, timeout,
  and rollback remain the protected device's.
- Discovery layout stays the v17 layout so the archived binder can rebind.
  Protocol tokens are envelope observations, not new discovery fields.
- If the archived program does not bind, v19 records the failure. It does not
  replace that program with `reference_actions` or `build_actions`.
- Observation repair is intentionally not an op language. Two edits, two
  discovery fields. A wrong request or a missing ACK is not a numeric typo.
- The symbolic template knows which machine it is executing on because the
  test condition names the machine. It does not infer the protocol by patching
  a failed learned rollout.
- One archive, no hyperparameter search, no claim beyond these two synthetic
  machines. Rejection tests check the envelope, not that the learned policy
  emits those rejects.

The negative timing control demands exactly one timeout in both preserved error logs. Every step of the subsequent retry must succeed and produce the reference effects. Nominal runs still require both logs to be empty. The first draft incorrectly required empty logs even after a deliberate timeout. The snapshot equality test excludes audit logs and checks the device state separately.
