"""Visible standalone boot with an exclusively owned virtual IDE image."""
import argparse
from pathlib import Path
import tempfile
import shutil

from experiments.native_modality_v14.machine.transport import Terminal, FirmwareTerminal
from .storage.disk import create, attach

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("image",type=Path)
    parser.add_argument("disk",type=Path)
    parser.add_argument("--new",action="store_true",help="create a new file, never overwrite")
    parser.add_argument("--firmware",type=Path,help="OVMF ROM directory for UEFI image")
    parser.add_argument("--display",default="default")
    args=parser.parse_args()
    if args.new:create(args.disk)
    with tempfile.TemporaryDirectory() as work:
        if args.firmware:
            nv=shutil.copyfile(args.firmware/"edk2-i386-vars.fd",Path(work)/"vars.fd")
            base=FirmwareTerminal(args.image,args.firmware,nv)
        else:
            base=Terminal(args.image)
        t=attach(base,args.disk)
        t.command[t.command.index("-display")+1]=args.display
        with t:
            print("Use /persist in the guest. Close QEMU only after DISK16 shows success.",flush=True)
            while True:
                try:
                    line=t._line(timeout=86400)
                except EOFError:
                    if t.process.wait(timeout=5):raise
                    break
                t.transcript.clear()
                if not line.startswith("BLOCK "):print(line,flush=True)

if __name__=="__main__":main()
