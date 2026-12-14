# Display, input and boot checks

Both launch paths enter the same long-mode runtime. The build derives the v15
platform and terminal in the output directory from the published v9, v10 and v14
sources. Each replacement must match exactly once. The serial ready marker
stays at REFLEX14 for existing transport clients. The workspace snapshot now
has format 2 and a 512-word extension. Only use matching guest versions.

## Device paths

The three numbers on the `DISPLAY` line from `/inspect` are display mode,
keyboard enable acknowledgement and mouse enable acknowledgement.

* Mode 1 uses the Multiboot linear framebuffer. The bootloader selects a
  mode before leaving UEFI. The guest accepts packed 800 × 600 BGRX, 32 bits
  per pixel and exactly 3,200 bytes per scanline. The page-aligned address must
  be at least 2 GiB and the entire buffer below 64 GiB. The implementation
  trusts the bootloader's descriptor. It cannot change a physical GPU mode.
* Mode 2 uses the QEMU standard VGA PCI device at bus zero, function zero,
  with the Bochs VBE interface. Include `-device VGA` with `-nodefaults`.
  QEMU direct kernel loading can warn that Multiboot VBE is unsupported.
  Mode 2 configures the display after kernel entry.
* Mode 0 means no compatible framebuffer. Serial remains available when
  present. The two paths map only page-rounded display bytes at a dedicated
  virtual address of 5 GiB with supervisor RW and NX permissions. The test
  writes from CPL3 to the first and last pixels must both page fault with
  code 7. The final MMIO page includes padding.

Input uses the PC 8042 controller with translation enabled, a US keyboard
layout and standard three-byte relative mouse packets. The timer wakes a
polling loop. Waits during device startup are bounded. Characters can be
lost if typed in a burst while the guest is busy. There is no native USB HID
driver. Pointer position starts at (400, 300). The virtual serial port can
be absent for display and input. External checkpoint transport still needs
a serial connection.

## Isolated test

Run from the root with Clang, LLD, llvm-objcopy, Python 3.11+, QEMU x86,
mtools and curl. Set QEMU_ROM to the directory containing
`edk2-x86_64-code.fd` and `edk2-i386-vars.fd`. Choose a fresh output directory.

```sh
v=experiments/native_modality_v15
d=$(mktemp -d)
REFLEX_V15_PROBE=1 "$v/build.sh" "$d/elf" fixture
REFLEX_V15_PROBE=1 "$v/build.sh" "$d/fw" fixture-firmware
python3 -m experiments.native_modality_v15.machine.firmware \
  --kernel "$d/fw/reflex-v15-mechanism.elf" --out "$d/probe.img" --loader-dir "$d/limine"
python3 -m experiments.native_modality_v15.machine.test_devices \
  "$d/elf/reflex-v15-mechanism.elf" --uart-free
python3 -m experiments.native_modality_v15.machine.test_devices \
  "$d/probe.img" --firmware "$QEMU_ROM" --uart-free
```

The optional probe replaces the desk only for the fixture builds. It paints
a coordinate gradient, echoes input events and marks mouse locations. This
isolates the drivers from policy and workspace changes. The test reads
three pixels through QEMU, verifies the keyboard sequence, relative motion,
press and release, checks page faults, watchdog and 236 workspace assertions,
then exercises a snapshot round trip. With `--uart-free` it boots a second
VM without COM1 and verifies pointer motion by reading the marked pixel.
The boot image and copied UEFI variables are ordinary files.

QEMU TCG on the development Mac returned mode 2 on direct ELF and mode 1
under OVMF, both with keyboard and mouse acknowledged. This is emulation
evidence. The device probe does not measure application or model quality.

