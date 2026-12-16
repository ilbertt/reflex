# Storage reliability

The v24 legacy ATA flush missed its guest deadline (WAIT18 reason 1). The original failure and subsequent passes remain preserved. A timeout does not establish whether the flush completed just after the deadline, the host delayed a poll, the virtual device stalled or the time calibration drifted.

The v25 build instruments the same polling loop, with no deadline increase. On a timeout it samples status again, emits CLOCK25 diagnostics and retains the write fence. A ready late sample narrows the possible timing but cannot establish completion before the deadline. Elapsed guest milliseconds, cycles per millisecond, largest gap in cycles, poll count, status, command, phase and maximum successful flush duration make the next incident more informative. Six simulated timing traces include missed deadlines. See the [guest notes](guest/README.md).

[Under concurrent CPU and synchronous file I/O pressure](results/reliability.json), 16 legacy persists interleaved with 16 Personal appends on the same emulated disk. The 99 measured flushes completed, with a maximum of 89.441 ms in the development run. Both stores recovered independently. Legacy recovery left the Personal state intact. The original timeout did not recur. **Root cause remains open.** No physical disk was tested.

The [guest smoke run](results/smoke.json) killed a pending draft, exercised stale admission, duplicate messages, simultaneous writers and atomic overflow with four installed functions. Two writers at the same revision had one winner. The C harness filled all 256 rows with 1,536 text cells, rejected the next row, restored, undid and injected a failed save under UBSan. The slot harness cut writes at five phases. Older boot, forced-termination, context and recovered-media tests are repeated separately.

## Recovery

Close the guest before copying a disk. Every existing personal disk is copied before opening. A normal shutdown saves another copy. The launcher checks a marker, size and SHA-256 after copying. These checks detect copy errors. They cannot detect a logically wrong but valid graph. After an interrupted write either complete generation may survive, or a corrupt slot may cause an older revision to appear. Check row count, references and revision on reopen. If unsure, preserve the current disk, select a previous pair from ~/.reflex-personal/backups and run `./reflex-live workspace import restored PATH.raw`, then `./reflex-live --workspace restored --offline`. Verify before resuming. Never retry a write with unknown acknowledgment blindly.
