# First physical boot

**Hardware status is untested.** The [device probe](machine/DEVICES.md) reached
the inherited framebuffer under OVMF and used the emulated PCI VGA fallback
with direct ELF loading. Both displayed a PS/2 pointer with COM1 absent.
Serial is optional for drawing and input. External checkpoint transfer and
detailed fault diagnosis still use COM1.

## Candidate and checklist

An economical candidate to borrow or reuse is the **2012 Dell OptiPlex 7010
SFF**, Core i5-3470, 4–8 GiB DDR3, integrated graphics, separate PS/2 mouse
and keyboard, and a 9-pin serial port. Dell documents this configuration and
the two PS/2 ports on the SFF. The USFF lacks those ports. Check the exact
chassis and board revision. The model name also appears on newer systems.
See [Dell's technical guide, pp. 7, 11–12 and 16](https://i.dell.com/sites/doccontent/shared-content/data-sheets/en/Documents/OptiPlex_7010_Technical_Guidebook.pdf#page=7)
and [Intel's processor specification](https://www.intel.com/content/www/us/en/products/sku/68316/intel-core-i53470-processor-6m-cache-up-to-3-60-ghz/specifications.html).
This candidate requires validation of every item below. No dedicated GPU or
internal drive is needed for the quantized model.

- [ ] **CPU.** One x86-64 boot processor with PAE, long mode, NX, FXSAVE,
  SSE2, SSSE3 and an advancing TSC. Prefer invariant TSC. The [entry code](../native_modality_v9/guest/entry.S)
  enables CPU features without checking CPUID first. Missing support can
  produce silence before diagnostics. No AVX requirement.
- [ ] **RAM.** Use 2 GiB as the emulation reference and at least 4 GiB for
  the first physical trial. The actual constraint is one contiguous usable
  firmware map entry covering 16 MiB up to the firmware kernel's `image_end`,
  including BSS, below 2 GiB with no overlapping reservations. Check the
  firmware build's `kernel.map` for the address. File length understates it.
- [ ] **Boot.** Existing x86-64 UEFI removable boot policy accepts the pinned
  Limine loader. No firmware changes, key enrollment or Secure Boot changes.
  The GPT/FAT32 image contains its model and requires no network.
- [ ] **Video.** Limine must pass a Multiboot 1 framebuffer with 800 × 600,
  32-bit BGRX pixels, pitch 3,200 bytes and a 4 KiB aligned base at or above
  2 GiB with the full buffer below 64 GiB. See [UEFI graphics output](https://uefi.org/specs/UEFI/2.11/12_Protocols_Console_Support.html)
  and the narrower [guest checks](machine/display.inc). Firmware logos do
  not establish handoff compatibility. The guest maps those pages at 5 GiB
  as supervisor-only RW and NX. Only the QEMU fallback uses Bochs registers.
- [ ] **Input.** Native 8042 controller, translated PS/2 keyboard and
  standard three-byte relative mouse. v15 polls ports 0x60 and 0x64 with
  IRQ1 and IRQ12 masked. USB HID support ends at firmware handoff unless
  the platform provides compatible emulation. Use real PS/2 for the trial.
- [ ] **Clock.** Legacy 8259 PIC and 8254 PIT. IRQ0 must reach the boot CPU
  for wakeups and the ring-3 deadline. Channel 2 via port 0x61 must work
  for calibration. That early wait remains unbounded. APIC-only interrupt
  routing is unsupported.
- [ ] **Storage and diagnostics.** A dedicated expendable USB stick of at
  least 1 GiB, an observer with a matching serial interface and a 16550
  compatible COM1 at 0x3f8 on IRQ4. Check electrical level and connector
  pinout in both equipment manuals before connecting. Use a matching
  null-modem connection for two RS-232 DTE ports. The guest has no disk
  writer or power-loss journal.

## Bounded first trial

1. Obtain authorization for the dedicated PC and for overwriting the specific
   removable medium. Verify the v15 release image SHA-256. Boot that exact
   image as a read-only USB device under OVMF and run the checks below first.
   Record the unchanged file hash after exit.
2. Identify the spare stick by serial number and capacity. Keep internal
   disks out of the write path. Image the verified file onto that stick
   with a raw image writer and compare the SHA-256 over exactly the image
   length read back. Stop on any ambiguity or mismatch.
3. With the PC off, connect the monitor, PS/2 devices, stick and diagnostic
   cable. Start private observer capture at 115200 baud, 8N1 without flow
   control. Power on, press F12 at the Dell logo and choose the one-time
   UEFI USB entry. See the [Dell SFF manual, p. 35](https://downloads.dell.com/manuals/all-products/esuprt_desktop/esuprt_optiplex_desktop/optiplex-7010_owner%27s%20manual2_en-us.pdf#page=35).
   The loader runs `EFI/BOOT/BOOTX64.EFI` then `KERNEL.ELF`. If no workspace
   or ready signal appears in 90 seconds, record the last visible stage and
   end this trial. Check the boot policy, low-memory map and PIT path.
4. Expect an empty workspace. The serial ready marker deliberately remains
   `REFLEX14 READY` plus calibrated cycles per millisecond. Enter `/inspect`
   and `/test`. Require `DISPLAY 1 1 1`, `FRAMEBUFFER_PROTECTION 7 7`,
   `WORKSPACE_CHECK 236 236` and `TEST 7 5 5 5 5 7 21 3 6 2 9`. A display
   mode of 0 means no compatible framebuffer. Mode 2 identifies the QEMU
   path. Stop on failed protections, a timer stall or unresponsive input.
5. Move the pointer in both directions. Type `/table 0 1 1 1`, then
   `/row 0 17 2 1`, `/edit 0 18 2 1` and `/export 0`. Verify the displayed
   row and exported values. Use only synthetic data. Next run the [workspace
   walkthrough](README.md) from an empty state and record the report value.
6. On the observer, follow the [serial transport](../native_modality_v14/machine/transport.py).
   Send `/save`, decode the ordered `BLOCK` hex chunks, verify length and
   CRC32 against `SNAPSHOT`, then append the little-endian four-byte CRC.
   Keep the resulting file and its SHA-256 privately. CRC does not
   authenticate a checkpoint. Only restore trusted matching v15 files.
7. For an authorized second boot, repeat step 3. Verify the checkpoint hash,
   send `/load BYTES SIGNED_CRC` excluding the trailer from BYTES, then
   `/block HEX` with at most 384 decoded bytes per line and `/restore`.
   Wait for `DONE 0` after each line. Require `RESTORED`, matching records
   and report values. Append a record and compare the first field of
   `STATS15` from `/stats` before and after the update. Confirm no new
   forward pass. Preserve the boot evidence privately.

The shortest compatibility improvements are a bounded early clock check,
more framebuffer pitches and pixel layouts, native USB HID and a validated
local checkpoint store. The probe covers the devices under emulation only.
