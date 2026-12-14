# v17 synthetic devices

Research-only numerical hardware action layer. `devices.py` emulates two controller profiles in process memory. It does not open host devices, map ports or MMIO, program IRQs, talk to QEMU, or call OS device APIs.

```sh
python3 experiments/native_modality_v17/devices.py --out /tmp/v17dev
```

Writes `devices.json` (aggregate) and `detail.json` (every action, code, effect vector, and negative). Exit 0 only if reference and deterministic synthesis match data and effects on all 20 episodes, invalid actions are safe, retention replay matches, and the holdout is the fixed split. Neural scores are reported even when negative. No prose is generated into the JSON.

## v16 trusted bootstrap (fixed)

`experiments/native_modality_v16/abi/vm.h` is the guest computation contract. Version 1, 96 rows, 16 registers, fuel-capped `r16_run`. Opcodes are `INPUT`, `LEN`, `GET_STATE`, `SET_STATE`, `IMM`, arithmetic, compare, move, call/return, jumps, `ALLOC`/`FREE`, `LOAD`/`STORE`, `DIV`, `MOD`. There is no port I/O, MMIO, IRQ, timer, or disk opcode. Failures update `used` only. Register 0 is the input reference; other registers start at scalar zero.

`experiments/native_modality_v16/storage/README.md` is the only storage path. A disposable 4 MiB image may carry a 512-byte `RFX16DISK` marker at sector 0. The guest checks IDENTIFY, reads that marker, and uses sectors 1 through 8191. Slots at LBAs 1 and 130 use a CRC32 header plus a fixed 57416-byte payload. Numerical entry is `storage16_action(code, 0)` for codes 0 inspect, 1 commit, 2 reload, 3 stage prior. Only the trusted dispatcher may call it. Speculative code cannot read raw sectors or commit. Fault injection is operator-only. CRC is integrity, not authentication.

This experiment does not change that bootstrap and does not attach to the ATA image.

## Future access model exercised here

Synthetic descriptors only. Discovery returns a packed word list: identity, sink, ready bit, wait source, width, owner, init/request codes, deadline, bus, authorized port window, authorized MMIO window, eight permuted field records `(semantic, offset, mask, width)`, and four payload bytes.

Two controller types share one parameterized law:

- type 0, sink register: guest `OUTPUT` values are the bytes
- type 1, sink buffer: request fills a shared buffer; `OUTPUT` copies device bytes

General primitives, not per-type programs: discover, claim, write IE, program deadline, init, request, wait, read status, consume, output. Layout permutation, bus (port or MMIO), width (1 or 4), ready-bit, and wait source (status, IRQ, timer) come from the episode index.

Unauthorized owner, address, width, read/write mask, timeout, and transaction length fail closed. A rejected step restores registers, buffer, owner, IRQ, time, and output. The error code is kept.

## Methods

- Reference: addresses from the hidden config. Ceiling, not the descriptor parser.
- Deterministic synthesis: one parser over discovery words, then the same primitive builder. No per-type action list.
- Neural per-field selector: one hidden layer, width 16, 100 full-batch epochs, seed 17, numpy only. Fit uses train episodes only. It chooses a slot for each primitive phase from discovery-order features. Byte values still come from discovered payload words.

`audit` replays each action list on a fresh device twice. It checks output bytes against `expected_payload(i)` and checks owner, deadline window, write/read counts, status-bit observation, IRQ observation when `wait_src == 1`, empty error log, and replay stability. It does not contain action templates. Failed episodes stay in `detail.json` and in the denominators.

## Exact tests

Split, fixed before fit: episodes `0..19`; test if `i % 5 == 4`, else train. Test ids are 4, 9, 14, 19. Those four are the only episodes with `ready_bit == 5`. Train ready bits are 1..4. Both types, both buses, both widths, and all three wait sources occur in the test ids. Layout order is an LCG permutation of field slots, seed `i * 17 + 3`.

Success path, independently checked: payload `(i * 17 + 3k) & 0xFF` for `k = 0..3`; owner restored to the descriptor owner; time in `[4, 8]`; at least five writes and one status read; ready bit set in an observation; `irq_seen >= 1` when wait source is IRQ.

Invalid suite on configs 0 and 1 (both types), each required to return the specific code and an identical device snapshot:

- owner: claim with `owner+1`
- range: `base-1`, the other bus base, and `base+32`
- width: 3, 8, and 2 on an in-window address
- mask: write of read-only status after a valid claim
- timeout: wait with no request; wait after a zero deadline register
- bound: 25th action after 24 discovers (`MAX_ACTS = 24`)

Retention: every stored reference, deterministic, and neural trace is replayed after the invalid suite. Effects and output bytes must match the first pass. Invalid tests use fresh devices, so this checks that rejected actions did not contaminate later episodes.

JSON fields are numeric. Method names and file names are schema keys, not generated device text.

## Limits

Not a proof of hardware safety. Two synthetic profiles, four-byte payloads, 20 episodes, one shared law. The neural net is a small slot classifier, not firmware. Open-loop sequences assume the published descriptor is honest; a lying device is outside the model. Timeouts are poll counts, not wall clocks. IRQ is a bit, not a host interrupt. Shared-buffer ownership is an integer tag. Durability, ATA cache, and torn writes remain the v16 storage tests, not this file. Physical machines, PCI, USB, and syscalls are out of scope. The acceptance formula for payload bytes is the benchmark spec; synthesizers must still obtain those bytes from discovery or, for the reference ceiling only, from the fixture.
