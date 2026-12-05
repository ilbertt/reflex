"""Reconstruct the two complete boot images from their new bytes and the unchanged public weights."""
import argparse
import gzip
import io
import json
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from experiments.native_modality_v9.boot_assets import region
from experiments.native_modality_v10.assets import digest

DIRECT="reflex-v12.elf"
DISK="reflex-v12-uefi.img"
EXPECTED={DIRECT:"4db309dd3f73e030bf94630fa18ff7ec3b31083cd7872d47753826d668777777",
          DISK:"18684175c17db45c98c5da71f38223bca39ecb011fcaf3f47bd501828860267e"}
V11="5042f95c6d98453d291a853d7672f9123cba3d63e9a6262ecaa5bcb9ed47067c"
ZSTD="a78c99856cf84a10e650a3898245119b1b2324c83880c0e5312fcfb81fd30f5d"

def copy_n(src,dst,n):
    while n:
        part=src.read(min(n,1024*1024))
        if not part:raise EOFError("unexpected end of .weights")
        dst.write(part);n-=len(part)

def bundle(base,elf,disk,out):
    if digest(base)!=V11:raise ValueError("unverified base ELF")
    off,n=region(base)
    with base.open("rb") as source,out.open("xb") as file,gzip.GzipFile(filename="",mtime=0,fileobj=file,mode="wb") as gz:
        source.seek(off);marker=source.read(4096)
        with tarfile.open(fileobj=gz,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            for name,path in ((DIRECT,elf),(DISK,disk)):
                if digest(path)!=EXPECTED[name]:raise ValueError(name)
                with path.open("rb") as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
                    start=data.find(marker)
                    if start<0 or data.find(marker,start+1)!=-1:raise ValueError("non-unique .weights location")
                    source.seek(off)
                    for i in range(0,n,1048576):
                        size=min(1048576,n-i)
                        if data[start+i:start+i+size]!=source.read(size):raise ValueError("model section differs")
                    for side,raw in (("prefix",data[:start]),("suffix",data[start+n:])):
                        item=tarfile.TarInfo(name+"."+side);item.size=len(raw);tar.addfile(item,io.BytesIO(raw))
    print("Verified that both final images share the complete v11 .weights section.",out.stat().st_size,digest(out))

def reconstruct(base,archive,dest,name):
    if name not in EXPECTED or digest(base)!=V11:raise ValueError("unknown image or unverified base")
    dest.mkdir(parents=True,exist_ok=True)
    target=dest/name
    if not target.exists():
        off,n=region(base)
        with tempfile.TemporaryDirectory(dir=dest) as scratch:
            tmp=Path(scratch)/name
            with tarfile.open(archive,"r:gz") as tar,base.open("rb") as src,tmp.open("xb") as dst:
                for side in ("prefix","suffix"):
                    part=tar.getmember(name+"."+side)
                    if not part.isfile() or part.size>64*1024*1024:raise ValueError("invalid image fragment")
                    with tar.extractfile(part) as fragment:shutil.copyfileobj(fragment,dst,1024*1024)
                    if side=="prefix":src.seek(off);copy_n(src,dst,n)
            if digest(tmp)!=EXPECTED[name]:raise ValueError("reconstructed image differs")
            try:os.link(tmp,target)
            except FileExistsError:pass
    if digest(target)!=EXPECTED[name]:raise ValueError(f"{target} differs")
    return target

def compress(raw,dest):
    target=dest/(DISK+".zst")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=dest) as scratch:
            packed=Path(scratch)/target.name
            subprocess.run(["zstd","-5","-T3","-q",str(raw),"-o",str(packed)],check=True)
            if digest(packed)!=ZSTD:raise ValueError("compressed bytes differ; raw disk was verified")
            try:os.link(packed,target)
            except FileExistsError:pass
    if digest(target)!=ZSTD:raise ValueError("existing compressed image differs")
    return target

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","elf","disk","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();bundle(a.base,a.elf,a.disk,a.out)
