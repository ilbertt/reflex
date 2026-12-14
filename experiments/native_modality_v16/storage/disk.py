"""A dedicated file-backed ATA master. The host knows only the volume marker."""
import os
from pathlib import Path
import stat

SIZE=4*1024*1024
MARKER=b"RFX16DISK".ljust(512,b"\0")


def create(path):
    path=Path(path)
    with path.open("xb") as f:
        f.truncate(SIZE)
        f.write(MARKER)
        f.flush()
        os.fsync(f.fileno())
    return path


def attach(t,path):
    path=Path(path).absolute()
    info=path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or info.st_size!=SIZE or "," in str(path):
        raise ValueError("use a dedicated 4 MiB regular file, no links or commas")
    with path.open("rb") as f:
        if f.read(512)!=MARKER:
            raise ValueError("missing Reflex virtual disk marker")
    # Legacy IDE on the i440FX machine. Boot media remain separate.
    t.command[t.command.index("-machine")+1]="pc"
    if "VGA" not in t.command:
        t.command.extend(["-device","VGA"])
    t.command.extend(["-drive",f"if=none,id=rxdata,file={path},format=raw,cache=writeback",
                      "-device","ide-hd,drive=rxdata,bus=ide.0,unit=0"])
    return t
