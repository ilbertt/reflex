"""Recover exact Q8 weights and tokenizer from the standalone public ELF; verify all sections."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import shutil

ROOT=Path(__file__).resolve().parent
RELEASE="https://github.com/ilbertt/reflex/releases/download/native-modality-v9-evidence"
ELF="019ac9dbc7192104463897ab2143faccedddb23979c2c0311b1ae3af7a33cdac"
DISK="5c37c04aec69068b6f2cb6b598ec8d80c02af936c64df76b749874f0009c9996"


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def fetch(dest,expected,name):
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
            subprocess.run(["curl","--fail","--silent","--show-error","--location","--proto","=https","--proto-redir","=https",
                            "--retry","3","--connect-timeout","30","--max-time","1200","-o",tmp.name,f"{RELEASE}/{name}"],check=True)
            if digest(Path(tmp.name))!=expected: raise ValueError(f"{name} download hash mismatch")
            os.link(tmp.name,dest)
    if digest(dest)!=expected: raise ValueError(f"existing {dest} differs")


def region(image):
    with image.open("rb") as f:
        header=f.read(52)
        if header[:6]!=b"\x7fELF\x01\x01":raise ValueError("unexpected Multiboot transport ELF")
        start=struct.unpack_from("<I",header,32)[0]
        stride,num,strings=struct.unpack_from("<HHH",header,46)
        assert stride==40 and strings<num<64
        f.seek(start)
        entries=[struct.unpack("<10I",f.read(stride)) for _ in range(num)]
        f.seek(entries[strings][4]);names=f.read(entries[strings][5])
    return next((e[4],e[5]) for e in entries if names[e[0]:].split(b"\0",1)[0]==b".weights")


def restore(image,dest,metadata):
    fetch(image,ELF,"reflex-v9.elf")
    layout=json.loads((metadata/"layout.json").read_text())
    offset,length=region(image)
    assert length==498991236 and image.stat().st_size==499061232
    dest.mkdir(parents=True,exist_ok=True)
    header=metadata/"lm_layout.h"
    if digest(header)!=layout["files"]["lm_layout.h"]:raise ValueError("unverified model layout")
    if not (dest/"lm_layout.h").exists():
        shutil.copyfile(header,dest/"lm_layout.h")
    if digest(dest/"lm_layout.h")!=layout["files"]["lm_layout.h"]:raise ValueError("local model layout differs")
    vocab_bytes=0x1dc7e3f0-0x1da2e400
    with image.open("rb") as src:
        for name,size in (("weights.bin",layout["size_bytes"]),("vocab.bin",vocab_bytes)):
            path=dest/name
            offset=(offset+63)//64*64
            if not path.exists():
                src.seek(offset)
                with tempfile.NamedTemporaryFile(dir=dest) as tmp:
                    remaining=size
                    while remaining:
                        data=src.read(min(1048576,remaining))
                        if not data:raise EOFError(name)
                        tmp.write(data);remaining-=len(data)
                    tmp.flush()
                    if digest(Path(tmp.name))!=layout["files"][name]:raise ValueError(f"{name} extraction mismatch")
                    os.link(tmp.name,path)
            if digest(path)!=layout["files"][name]:raise ValueError(f"existing {name} differs")
            offset+=size
    print("Verified boot image and recovered pretrained Q8 tensor and vocabulary files.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--quant",type=Path,required=True)
    p.add_argument("--metadata",type=Path,required=True)
    p.add_argument("--disk",type=Path)
    a=p.parse_args()
    restore(a.image,a.quant,a.metadata)
    if a.disk:fetch(a.disk,DISK,"reflex-v9-uefi.img.zst")
