# v17 synthetic device benchmark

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

Discovery returns a packed list of identity, transfer direction, ready bit, wait source, width, owner, init/request codes, timing, bus, port and MMIO windows, and eight permuted field records `(semantic, offset, mask, width)`. Only the register writer receives its four input bytes at discovery. The sensor profile deposits four bytes into its owned buffer on request.

Two controller types share one parameterized law:

- type 0, sink register: guest `OUTPUT` values are the bytes
- type 1, sink buffer: request fills a shared buffer; `OUTPUT` copies device bytes

The numerical wire row is six unsigned 32-bit integers `(operation, address, width, value, owner, auxiliary)`. IDs 0–6 select discovery, claim, write, wait, consume, output and read. The fixed transaction order is discovery, claim, interrupt enable, deadline setup, initialization, length setup, request, wait, status read, consume and four byte transfers. The controller binds register slots, bus, widths, values, wait source and a one-bit consume mask. The neural selector chooses the seven slot fields only. Other parameters, including the status mask, come directly from the descriptor. This tests parameterized controller construction. It cannot infer an unknown transaction order.

The trusted harness supplies a principal outside the action tuple. Every action except discovery must match both that principal and the device grant. Raw writes cannot set ownership. Wrong owner, address, width, read/write mask, timeout and excessive transaction length fail closed. A rejected step restores registers, buffer, owner, IRQ, time, and output. Attempts and error counters remain charged. Limits are 24 attempts, 16 wait polls, an eight-byte private buffer, four data bytes and one 32-byte register bank at four-byte spacing. No delegated host action exists.

## Methods

- Reference: addresses from the hidden config. Ceiling, not the descriptor parser.
- Deterministic synthesis: one parser over discovery words, then the same primitive builder. No per-type action list.
- Neural per-field selector uses one hidden layer, width 16, 100 full-batch epochs, seed 17, NumPy only. It learns slot selection from training descriptors and phase features.

`audit` replays each action list on a fresh device twice. It checks output bytes against `expected_payload(i)` and checks owner, deadline window, write/read counts, status-bit observation, IRQ observation when `wait_src == 1`, empty error log, and replay stability. It does not contain action templates. Failed episodes stay in `detail.json` and in the denominators.

## Exact tests

Split, fixed before fit: episodes `0..19`; test if `i % 5 == 4`, else train. Test ids are 4, 9, 14, 19. Those four are the only episodes with `ready_bit == 5`. Train ready bits are 1..4. Both types, both buses, both widths, and all three wait sources occur in the test ids. Layout order is an LCG permutation of field slots, seed `i * 17 + 3`.

Success path, independently checked: payload `(i * 17 + 3k) & 0xFF` for `k = 0..3`; owner restored to the descriptor owner; time in `[4, 8]`; at least five writes and one status read; ready bit set in an observation; `irq_seen >= 1` when wait source is IRQ.

The rejection suite covers configurations 0–3, spanning both profiles and both buses. Each rejected action must return the expected code and an identical simulated state.

- owner checks cover untrusted principals and forged owner arguments across claim, write, wait, read, consume and output
- range: `base-1`, the other bus base, and `base+32`
- width checks cover 3, 8 and 2, invalid wait width and an oversized one-byte write
- mask checks reject writes to status and ownership and reads of control
- timeout: wait with no request; wait after a zero deadline register
- state and bound checks reject an incorrect status mask, malformed packets, oversized waits, out-of-order buffer indices and a 25th action

Every test profile also retries the actual controller after a forced one-tick timeout and checks the output bytes. A separate data-path mutation checks whether a deliberately changed transmit byte or buffered sensor sample is transferred unchanged. Expected output is judged outside the simulator.

Retention: every stored reference, deterministic, and neural trace is replayed after the invalid suite. Effects and output bytes must match the first pass. Invalid tests use fresh devices, so this checks that rejected actions did not contaminate later episodes.

JSON fields are numeric. Method names and file names are schema keys, not generated device text.

## Limits

This is finite simulation evidence. Two profiles share one transaction law. Open-loop sequences assume an honest descriptor. Wait sources are selector tags on a common poll model. IRQ is an emulated bit and time is measured in ticks. Each simulated device has one buffer owner. A successful replay of a failed trajectory establishes reproducibility of the failure only. The v16 storage suite separately covers durability and torn writes. Physical devices, PCI, USB, arbitrary DMA, host I/O, protocol discovery and controller deployment are outside this experiment.
