# Dedicated virtual ATA disk

The QEMU PC machine provides a file-backed four MiB primary IDE master. The host can create a **new** regular image with a 512-byte zero-padded RFX16DISK marker at sector zero. It never lays out records, writes checkpoint data or supplies recovery decisions. The guest verifies IDENTIFY capacity, reads the marker before enabling writes and accesses sectors 1 through 8191 only. Use a disposable regular file in a trusted directory. No physical devices, partitions or host disk mappings.

For Python tests, call `create(path)` once from `experiments.native_modality_v16.storage.disk`. Then use `with attach(Terminal(image),path) as t:` or attach to a FirmwareTerminal before opening it. The launcher selects the PC machine with legacy ATA, even when booting the separate UEFI USB image. Sector operations use 28-bit PIO, bounded polling and FLUSH CACHE. A transport fault blocks writes until reboot.

The numerical API is `storage16_action(code,0)` for the one attached volume. Codes 0, 1, 2 and 3 inspect, commit, reload and stage the prior generation. Every action is synchronous. Only the trusted dispatcher can invoke it. Speculative computations have no raw disk access or capability to initiate a commit. Fault injection is a separate operator-only test hook.

* `/disk` reports DISK16 mounted, latest storage generation, last result code, payload bytes and write-blocked flag. RECOVERY16 counts initial mount cycles. Use the READY cycles-per-millisecond calibration for timing. An empty disk has no valid generation.
* `/persist` publishes a new generation and returns WRITE16 cycles. Wait for successful completion. Ordinary edits affect RAM until explicitly committed.
* `/recover` reloads the newest valid generation. `/previous` loads the prior valid generation into RAM. `/persist` after that operation commits the rollback as a new generation. READ16 counts explicit load cycles. Reboot automatically loads committed state.
* `/cut N` is an intentional destructive test on disposable media. It starts persistence, prints CUT16 N and halts at that phase so the test process can kill QEMU. Never use it on working data.

The payload includes v14 objects, examples, record tables, subscriptions and dependent cells, the v15 report shelf with prior recipes and the v16 jobs region. The machine rebuilds protected code, checks pinned versions and replays evidence. Incomplete drafts and transient keyboard input are excluded. The legacy serial snapshot transport remains available as format 3 for diagnostics. A CRC-valid but semantically invalid payload fences subsequent writes. If both copies are invalid there is no state to recover. CRC detects accidental damage and provides no authentication.

## Failure tests

On the emulation host, run the following command from the repo root. Choose a new output directory.

```sh
python3 -m experiments.native_modality_v16.storage.crash /path/to/reflex-v16.elf /tmp/crash16
```

The driver acquires three leaves in the production guest. It tests an edit that adds and changes records and replaces a report while switching its dependency from subtraction to multiplication. It kills QEMU before persistence at four edit boundaries and during a checkpoint after invalidation, halfway through payload I/O, after the body flush, after publication and after the final flush. The fourth phase admits either intact generation because the acknowledged write may have reached stable media before flush. Every reboot checks results, underlying records, leaf behavior, pins and zero report inference. The rollback tests cover a lost staged rollback, explicit reread and committed rollback. Additional tests damage the newest body, then both bodies.

The harness copies previously committed virtual media to isolate each scenario. It does not import host-serialized state. Traces and the raw disks stay outside Git. Killing a QEMU process does not remove power from the host or model all device cache failures. Physical durability remains untested.

## Media format and lower-level verification

Two slots start at LBAs 1 and 130. Each uses one 512-byte header followed by at most 128 body sectors. The header starts with five little-endian 32-bit words. They encode magic 0x36584652, slot number, payload bytes, positive generation and payload CRC32. The last header word contains CRC32 over the first 508 bytes. Body integrity covers exactly the declared payload length, with zero padding to a sector boundary. Both checks use the reflected IEEE polynomial. This build requires a fixed 57,416-byte payload. New formats require a new volume. Capacity reserved for the slots is 132,096 bytes. The rest of the 4 MiB medium beyond the initial marker and slots is unused.

Loading scans both slots for a valid header and body, picks the newest valid generation or its predecessor and rereads the chosen body into trusted staging memory before semantic checks. Equal positive generations are ambiguous and fail closed. Saving targets only the older or invalid slot. The guest flushes an invalid header, fills and flushes the body, publishes the new header then flushes again. It refuses to wrap generation 2,147,483,647. One committed generation survives interruption of the other under the tested barrier assumptions. A failed publication or final flush can have an ambiguous outcome. Reboot and inspect before submitting another change.

For a separate in-memory block device test on Boat, use

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all experiments/native_modality_v16/storage/store_test.c -o /tmp/store16
/tmp/store16
```

With a three-sector body, this checks every surviving prefix at each of five writes, all three flush failures and eight read failures. It checks both retention and loss of volatile writes. A 65,536-byte body covers maximum capacity separately. The test injects deterministic torn prefixes rather than all possible bit corruption patterns.

## Independent cache model

Grok 4.7 supplied a separate two-slot design and cached-media test harness. The deployed store was written independently while that work was in progress. Both protocols invalidate, flush, publish the body, flush, publish the header and flush. Grok placed the headers together and checked the first 20 header bytes. The deployed format pairs each header with its own body, binds the slot index and checks the first 508 bytes. Its generation query reads the last scan result. Grok’s design rescans on every query. A read failure in the deployed store aborts slot selection before any write.

The systems worker adapted the independent tests to those offsets and generation semantics in `barriers_test.c`. Grok’s length-lock case exposed a cross-size overwrite risk in the initial store. The guard now refuses an otherwise intact header declaring a different payload size, even before reading its body. The test requires zero attempted writes and identical stable bytes in this case.

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all experiments/native_modality_v16/storage/barriers_test.c -o /tmp/barriers
/tmp/barriers
```

The harness exercises each write limit at 1, 513 and 65,536 bytes, phase-by-phase cache loss, independent CRC and header checks, latest and prior recovery, partial padding, malformed arguments, body damage and a torn header despite a successful simulated flush. That last case checks fallback on reload. Durability after a success receipt still assumes honest device flushes.
