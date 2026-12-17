# V26 virtual disk | initial Boat run

The v24 legacy flush deadline remains **unattributed**. The timeout is
not the older v18 poll exhaustion: the archived v18 transcript in the v18.1
release is a busy ATA `0xe7`, status `0xc0`, after 449083615 cycles at
4303670 cycles/ms (104.35 ms), not evidence of a two-second device timeout.
Do not substitute that trace for the v24 incident. No timing sample from
v24 separates prolonged guest descheduling from persistent device busy.

The v26 builder retains v25's instrumented `ata_wait` in the shared driver,
including the original 2000 ms TSC and 100000000-poll bounds. It samples
status again at a deadline for diagnosis **without** converting the failed
write to success. The six controlled traces check the case where the last
status was busy and the later sample is ready, continuous busy, a late
device error, absent device, success and frozen clock. The late-ready
case is consistent with lost scheduling time but cannot by itself prove it.
On recurrence, preserve the disk, request COM2 diagnostics before reboot,
and compare opcode, phase, status, reason, poll count, late sample and
maximum successive TSC gap with host scheduling and I/O timestamps.

`guest/system.sh regress` exercised the marked disk under concurrent CPU
and filesystem load on Boat. Twelve legacy and twelve COM2 saves succeeded.
Longest sampled flush in the loaded run was 4.082 ms, maximum guest legacy
save 78.506 ms. The smoke run saw a 54.619 ms flush. Across three disposable
copies of the older incident disk, 60 writes and subsequent cold checks
passed, maximum whole save 168.214 ms. No reproduction is not a fix.

### Acknowledgment protocol

The host supplies the original revision and a positive transaction ID.
Every staged packet is numbered. An append in a draft is visible to preview,
not durable independently. One commit stores the ticket in the same CRC'd
generation as the data. A retry reconciles that pair; it never replans a
write against a newer revision. A different later revision or rollback is
not proof that an old write is still present. An uncertain reply means
reconcile or ask, not “saved”. This is a last-commit witness, not a forever
log. After acknowledged manual undo or restoration of an older backup,
clients must discard outstanding tickets.

In `guest/check.py` the client discarded the commit response after one byte
and killed the emulator. Revision 7 contained the row once, retry failed
closed, and a distinct ticket intentionally saved the same values at 8.
Capacity checks cover 256 × 6 text cells, overflow rejection and failed-save
atomicity. Workers are ephemeral; subscriptions and functions survive reboot.
Do not open an older workspace as a v26 disk. The on-disk layout differs.
