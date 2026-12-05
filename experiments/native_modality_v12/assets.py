"""Restore checksum-identical v12 boot media using the immutable public v11 model section."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from experiments.native_modality_v10.assets import digest
from experiments.native_modality_v11.assets import fetch as fetch_base
from scripts.restore_research_artifacts import download
from .image_bundle import DIRECT,DISK,EXPECTED,V11,ZSTD,reconstruct,compress,copy_n
from experiments.native_modality_v9.boot_assets import region

BASE="https://github.com/ilbertt/reflex/releases/download/native-modality-v12-evidence"
IMAGES={DIRECT:EXPECTED[DIRECT],DISK+".zst":ZSTD}
BUNDLE="reflex-v12-images.tar.gz"
BUNDLE_SHA="169c1b68bcc9cbb0f1c2cc8da58d3c37e61d2dc1e42f846def9b4a67364bf861"

def restore(dest,base,only=None):
    if not base.exists():
        if base.name!="reflex-v11.elf":raise ValueError("use the released reflex-v11.elf as the base")
        fetch_base(base.parent,base.name)
    if digest(base)!=V11:raise ValueError("base v11 image checksum differs")
    dest.mkdir(parents=True,exist_ok=True)
    pack=dest/BUNDLE
    if not pack.exists():
        with tempfile.TemporaryDirectory(dir=dest) as work:
            path=Path(work)/BUNDLE
            download(BASE+"/"+BUNDLE,path)
            if digest(path)!=BUNDLE_SHA:raise ValueError("downloaded image bundle differs")
            try:os.link(path,pack)
            except FileExistsError:pass
    if digest(pack)!=BUNDLE_SHA:raise ValueError("existing image bundle differs")
    if only in (None,DIRECT):reconstruct(base,pack,dest,DIRECT)
    if only in (None,DISK,DISK+".zst"):
        raw=reconstruct(base,pack,dest,DISK)
        if only!=DISK:compress(raw,dest)
    print("Verified published v12 boot images.")

def model_files(base,destination,layout):
    """The released v11 section begins with the same aligned Qwen weights and vocabulary."""
    meta=json.loads(layout.read_text())
    offset,_=region(base);destination.mkdir(parents=True,exist_ok=True)
    with base.open("rb") as src:
        for name,size in (("weights.bin",meta["size_bytes"]),("vocab.bin",2424816)):
            target=destination/name;expected=meta["files"][name];offset=(offset+63)//64*64
            if not target.exists():
                with tempfile.NamedTemporaryFile(dir=destination) as tmp:
                    src.seek(offset);copy_n(src,tmp,size);tmp.flush()
                    if digest(Path(tmp.name))!=expected:raise ValueError(f"{name} extracted checksum differs")
                    try:os.link(tmp.name,target)
                    except FileExistsError:pass
            if digest(target)!=expected:raise ValueError(f"{target} differs")
            offset+=size

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--base",type=Path,default=Path(__file__).resolve().parents[1]/"native_modality_v11/.runs/release/reflex-v11.elf")
    p.add_argument("--quant",type=Path);p.add_argument("--layout",type=Path)
    p.add_argument("--only",choices=(DIRECT,DISK,DISK+".zst"));a=p.parse_args()
    if bool(a.quant)!=bool(a.layout):p.error("--quant and --layout go together")
    restore(a.dest,a.base,a.only)
    if a.quant:model_files(a.base,a.quant,a.layout)
