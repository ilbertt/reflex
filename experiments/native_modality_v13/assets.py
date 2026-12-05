"""Publish or restore v13 media using the unchanged, checksum-pinned public model tensors."""
import argparse
import gzip
import io
import json
import mmap
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from experiments.native_modality_v9.boot_assets import region
from experiments.native_modality_v10.assets import digest
from experiments.native_modality_v11.assets import fetch as fetch_base
from experiments.native_modality_v12.image_bundle import copy_n,V11
from scripts.restore_research_artifacts import download

ROOT=Path(__file__).resolve().parent
RELEASE="https://github.com/ilbertt/reflex/releases/download/native-modality-v13-evidence"
DIRECT="reflex-v13.elf"
DISK="reflex-v13-uefi.img"
BUNDLE="reflex-v13-images.tar.gz"
META=ROOT/"results/images.json"

def pack(base,image,disk,archive,metadata):
    if digest(base)!=V11:raise ValueError("unexpected source image")
    offset,length=region(base)
    outputs={}
    with base.open("rb") as src,archive.open("xb") as f,gzip.GzipFile(filename="",mtime=0,fileobj=f,mode="wb") as gz:
        with tarfile.open(fileobj=gz,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            src.seek(offset);needle=src.read(4096)
            for name,path in ((DIRECT,image),(DISK,disk)):
                with path.open("rb") as inp,mmap.mmap(inp.fileno(),0,access=mmap.ACCESS_READ) as data:
                    start=data.find(needle)
                    if start<0 or data.find(needle,start+1)!=-1:raise ValueError("nonunique model prefix")
                    src.seek(offset);shared=0
                    while shared<length:
                        size=min(length-shared,1024*1024)
                        if data[start+shared:start+shared+size]!=src.read(size):break
                        shared+=size
                    if shared<490_000_000:raise ValueError("unexpected pretrained tensor layout")
                    for side,raw in (("prefix",data[:start]),("suffix",data[start+shared:])):
                        item=tarfile.TarInfo(name+"."+side);item.size=len(raw);tar.addfile(item,io.BytesIO(raw))
                    outputs[name]=dict(bytes=len(data),sha256=digest(path),shared_bytes=shared)
    metadata.write_text(json.dumps(dict(base_sha256=V11,archive_sha256=digest(archive),images=outputs),indent=2,sort_keys=True)+"\n")

def checked_download(directory,name,url,expected):
    target=directory/name
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=directory) as work:
            part=Path(work)/name;download(url,part)
            if digest(part)!=expected:raise ValueError(f"{name} download hash mismatch")
            try:os.link(part,target)
            except FileExistsError:pass
    if digest(target)!=expected:raise ValueError(f"{target} hash mismatch")
    return target

def restore(base,dest,only,metadata=META):
    info=json.loads(metadata.read_text());dest.mkdir(parents=True,exist_ok=True)
    if not base.exists():
        if base.name!="reflex-v11.elf":raise ValueError("specify the released v11 ELF")
        fetch_base(base.parent,base.name)
    if digest(base)!=info["base_sha256"] or info["base_sha256"]!=V11:raise ValueError("wrong v11 base")
    packfile=checked_download(dest,BUNDLE,RELEASE+"/"+BUNDLE,info["archive_sha256"])
    offset,length=region(base)
    with base.open("rb") as src,tarfile.open(packfile,"r:gz") as tar:
        for name in (DIRECT,DISK):
            if only and only!=name:continue
            rec=info["images"][name];target=dest/name
            if not target.exists():
                with tempfile.TemporaryDirectory(dir=dest) as work:
                    rebuilt=Path(work)/name
                    with rebuilt.open("xb") as out:
                        for side in ("prefix","suffix"):
                            item=tar.getmember(name+"."+side)
                            if not item.isfile() or not 0<=item.size<=64*1024*1024:raise ValueError("invalid fragment")
                            with tar.extractfile(item) as part:shutil.copyfileobj(part,out,1024*1024)
                            if side=="prefix":
                                n=rec["shared_bytes"]
                                if not 0<n<=length:raise ValueError("invalid shared span")
                                src.seek(offset);copy_n(src,out,n)
                    if digest(rebuilt)!=rec["sha256"]:raise ValueError("reconstruction mismatch")
                    try:os.link(rebuilt,target)
                    except FileExistsError:pass
            if target.stat().st_size!=rec["bytes"] or digest(target)!=rec["sha256"]:raise ValueError(f"{target} differs")
            print("Verified",name,rec["sha256"])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);commands=p.add_subparsers(dest="action",required=True)
    a=commands.add_parser("pack")
    for k in ("base","image","disk","archive"):a.add_argument("--"+k,type=Path,required=True)
    a.add_argument("--metadata",type=Path,default=META)
    r=commands.add_parser("restore");r.add_argument("--dest",required=True,type=Path)
    r.add_argument("--base",type=Path,default=ROOT.parent/"native_modality_v11/.runs/release/reflex-v11.elf")
    r.add_argument("--only",choices=(DIRECT,DISK));opts=p.parse_args()
    if opts.action=="pack":pack(opts.base,opts.image,opts.disk,opts.archive,opts.metadata)
    else:restore(opts.base,opts.dest,opts.only)
