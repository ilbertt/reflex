"""Visible QEMU frontend. Carries snapshot bytes only. No application knowledge."""
import argparse
import os
from pathlib import Path
import struct
import tempfile
import zlib
from experiments.native_modality_v14.machine.transport import Terminal, restore, _ok


def receive(t, path, *, once=False):
    payload = None
    while True:
        try:
            line = t._line(timeout=86400)
        except EOFError:
            if t.process.wait(timeout=5):
                raise
            break
        t.transcript.clear()
        if line.startswith("SNAPSHOT "):
            size, crc = map(int,line.split()[1:])
            if not 0 < size <= 1 << 20:
                raise ValueError("invalid guest checkpoint length")
            payload = bytearray()
        elif line.startswith("BLOCK ") and payload is not None:
            payload.extend(bytes.fromhex(line[6:]))
            if len(payload) > size:
                raise ValueError("excess snapshot bytes")
        elif line.startswith("DONE ") and payload is not None:
            if (not line.startswith("DONE 0 ") or len(payload) != size or
                    zlib.crc32(payload) != crc & 0xffffffff):
                raise ValueError("incomplete guest save, previous file retained")
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
                f.write(payload + struct.pack("<i",crc))
                f.flush()
                os.fsync(f.fileno())
            os.replace(f.name,path)
            print("Saved",path,flush=True)
            if once:
                return
            payload = None
        else:
            print(line,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("elf",type=Path)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--display",default="default")
    args = parser.parse_args()
    t = Terminal(args.elf)
    t.command[t.command.index("-display")+1] = args.display
    t.command += ["-device","VGA"]
    with t:
        if args.checkpoint.exists():
            _ok(restore(t,args.checkpoint.read_bytes()))
            print("Opened",args.checkpoint,flush=True)
        print("Type /save in the guest and wait for Saved here before closing.",flush=True)
        receive(t,args.checkpoint)


if __name__=="__main__":
    main()
