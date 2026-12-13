# Physical test bench

A dedicated x86-64 industrial PC with a documented legacy UART and native PIC/PIT compatibility is the practical first target. Require PAE, long mode, NX, SSE2 and SSSE3, an advancing TSC, one boot CPU receiving legacy interrupts and removable x86-64 UEFI boot. Start with 4 GiB installed RAM (2 GiB is the emulation reference). A usable contiguous firmware range must cover the entire linked image from 16 MiB including BSS, even on a system with ample total memory. Read the measured endpoint in the v14 layout receipt.

## Before the first boot

- Use an expendable removable medium of at least 1 GiB and an authorized operator. Identify it by serial and capacity. The current policy must already accept the pinned unsigned Limine loader. Keep other system disks out of the media-writing path.
- Verify the v14 disk against the release SHA-256, test the exact file as read-only removable media under OVMF, then image only the dedicated stick and compare the written byte range against the same hash.
- Confirm a 16550-compatible UART at 0x3f8 on IRQ4. Check the board manual for connector pinout and electrical level. Connect crossed RX/TX and common ground with the appropriate level conversion. Capture 115200 baud, 8N1, no flow control from power-on. A USB serial receiver on the observing computer is suitable.
- The guest programs an 8259 PIC and relies on IRQ0 and IRQ4 reaching the boot processor. The PIT must expose channel 0 for periodic interrupts and channel 2 via port 0x61 for calibration. Firmware support for a USB keyboard or serial console alone does not establish those runtime paths.

## One-time boot and diagnosis

Select the dedicated USB device in the one-time UEFI boot menu. Firmware loads EFI/BOOT/BOOTX64.EFI from the GPT FAT32 ESP, then Limine transfers KERNEL.ELF using Multiboot 1. The model is inside the ELF. Preserve the boot screen and UART trace. Expect REFLEX14 READY and the calibrated cycles per millisecond. Issue /inspect and /test. Confirm the empty slots and WORKSPACE_CHECK 236 236 before the example workflows. Export a small collection and save workspace state over serial. On a subsequent authorized test boot, restore it, check dependency pins and append one record. Verify the resulting update and unchanged inference count.

| Last observation | What to check first |
|---|---|
| No removable boot option or loader rejection | Media read-back, GPT/ESP, loader path, firmware architecture and existing signature policy |
| Loader reached but no kernel | Multiboot header, kernel path, requested graphics mode, contiguous low memory |
| No UART bytes | Receiver voltage and wiring, COM1 decode and baud, CPU prerequisites, early calibration stall |
| Memory-map error or insufficient RAM | Reserved firmware holes in the exact linked window and the handoff map |
| READY, then no response | IRQ4 routing, UART OUT2, receiver flow control. The historical symbol name serial_irq9 still denotes IRQ4. |
| Commands work but events stall | PIT channel 0, IRQ0, TSC calibration and interrupt masking |

## Compatibility work in priority order

1. Bound the early PIT channel-2 wait and emit stage markers. Check CPU capabilities and explain missing instruction support before model load.
2. Add a polling serial fallback and support a configurable UART base. For APIC-only machines, derive interrupt routes from firmware tables and replace legacy calibration with a validated hardware clock source.
3. The existing Multiboot header requests a framebuffer. A minimal mapped framebuffer logger would reveal early errors on boards without COM1. It would still need an input path. Firmware console input and graphics protocols are boot services and cannot simply be called after handoff. A boot-time diagnostic screen or a small native input driver is needed.
4. An external serial snapshot transport can preserve workspace bytes. Autonomous physical power-loss recovery would additionally require a supported persistent device, atomic writes and recovery validation. Physical cold boot, UART routing, firmware maps and durable storage remain unverified.

Derived from Grok's independent v13 source and image review, checked against the shared entry code and v14 deployment procedure.
