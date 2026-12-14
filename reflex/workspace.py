"""Launch a standalone Reflex image from the source checkout.

The host attaches a dedicated file as the primary virtual IDE disk. Only the
guest understands the checkpoint, application state and executable programs.
"""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import stat
import tempfile


SIZE = 4 * 1024 * 1024
MARKER = b"RFX16DISK".ljust(512, b"\0")


def _disk_path(path):
    path = Path(path).absolute()
    if "," in str(path):
        raise ValueError("the QEMU disk path cannot contain commas")
    return path


def create(path):
    """Create new media without replacing any existing path."""
    with _disk_path(path).open("xb") as f:
        f.truncate(SIZE)
        f.write(MARKER)
        f.flush()
        os.fsync(f.fileno())
    return Path(path)


def attach(t, path):
    """Check the volume envelope before changing an unstarted QEMU transport."""
    path = _disk_path(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != SIZE:
        raise ValueError("use a dedicated 4 MiB regular file, no links")
    with path.open("rb") as f:
        if f.read(len(MARKER)) != MARKER:
            raise ValueError("missing Reflex virtual disk marker")
    t.command[t.command.index("-machine") + 1] = "pc"
    if "VGA" not in t.command:
        t.command.extend(["-device", "VGA"])
    t.command.extend([
        "-drive", f"if=none,id=rxdata,file={path},format=raw,cache=writeback",
        "-device", "ide-hd,drive=rxdata,bus=ide.0,unit=0",
    ])
    return t


@contextmanager
def boot(image, disk, firmware=None, display="default"):
    """Use the existing disconnected transport for both direct and UEFI boot."""
    from experiments.native_modality_v14.machine.transport import FirmwareTerminal, Terminal

    with tempfile.TemporaryDirectory() as work:
        if firmware:
            nvram = shutil.copyfile(Path(firmware) / "edk2-i386-vars.fd", Path(work) / "vars.fd")
            terminal = FirmwareTerminal(image, firmware, nvram)
        else:
            terminal = Terminal(image)
        attach(terminal, disk)
        terminal.command[terminal.command.index("-display") + 1] = display
        with terminal:
            yield terminal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("disk", type=Path)
    parser.add_argument("--new", action="store_true", help="create a new file, never overwrite")
    parser.add_argument("--firmware", type=Path, help="OVMF ROM directory for a UEFI image")
    parser.add_argument("--display", default="default")
    args = parser.parse_args(argv)
    if not args.image.is_file():
        parser.error("provide a regular boot image file")
    if args.new:
        create(args.disk)
    with boot(args.image, args.disk, args.firmware, args.display) as terminal:
        print("Use /persist in the guest. Close QEMU only after DISK16 shows success.", flush=True)
        while True:
            try:
                line = terminal._line(timeout=86400)
            except EOFError:
                if terminal.process.wait(timeout=5):
                    raise
                break
            terminal.transcript.clear()
            if not line.startswith("BLOCK "):
                print(line, flush=True)


if __name__ == "__main__":
    main()
