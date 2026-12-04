"""Verify direct and UEFI images; extract their shared Qwen model using the ELF section table."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from experiments.native_modality_v9.boot_assets import region

BASE="https://github.com/ilbertt/reflex/releases/download/native-modality-v10-evidence"
ELF="deaa8e32c4472db4a3cdb146f4efce3e7ca0823bfd53c2fbf8c814c18799d8d8"
DISK="d0818025f486c9a7d7cad45d79cd737d0c2847d9322d721d975981b35485a641"


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def fetch(dest,name,checksum):
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
            subprocess.run(["curl","--fail","--silent","--show-error","--location","--proto","=https","--proto-redir","=https",
                            "--retry","3","--connect-timeout","30","--max-time","1200","-o",tmp.name,f"{BASE}/{name}"],check=True)
            if digest(Path(tmp.name))!=checksum:raise ValueError(f"{name} download hash mismatch")
            os.link(tmp.name,dest)
    if digest(dest)!=checksum:raise ValueError(f"existing {dest} differs")


def restore(image,quant,data):
    fetch(image,"reflex-v10.elf",ELF)
    meta=json.loads((data/"infer/layout.json").read_bytes())
    offset,length=region(image)
    assert length==507985804
    quant.mkdir(parents=True,exist_ok=True)
    layout=data/"infer/lm_layout.h"
    if not (quant/"lm_layout.h").exists():shutil.copyfile(layout,quant/"lm_layout.h")
    if digest(quant/"lm_layout.h")!=meta["files"]["lm_layout.h"]:raise ValueError("model layout differs")
    with image.open("rb") as src:
        for name,size in (("weights.bin",meta["size_bytes"]),("vocab.bin",2424816)):
            target=quant/name
            offset=(offset+63)//64*64
            if not target.exists():
                src.seek(offset)
                with tempfile.NamedTemporaryFile(dir=quant) as tmp:
                    remaining=size
                    while remaining:
                        block=src.read(min(remaining,1048576))
                        if not block:raise EOFError(name)
                        tmp.write(block);remaining-=len(block)
                    tmp.flush()
                    if digest(Path(tmp.name))!=meta["files"][name]:raise ValueError(f"unverified {name}")
                    os.link(tmp.name,target)
            if digest(target)!=meta["files"][name]:raise ValueError(f"existing {name} differs")
            offset+=size
    print("Verified the v10 ELF, Qwen vocabulary and quantized pretrained tensors.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("image","quant","data"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--disk",type=Path)
    a=p.parse_args()
    restore(a.image,a.quant,a.data)
    if a.disk:fetch(a.disk,"reflex-v10-uefi.img.zst",DISK)
