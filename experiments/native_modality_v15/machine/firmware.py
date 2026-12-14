"""Package an existing neural ELF as a GPT/FAT32 UEFI removable-media *file*."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import uuid
import zlib

REV="7a9013f305de0bea1f6310e76e7baba30499fef0"
SHA="91ef81c1f95c4ac8bf77c4393a0b2fcd2628550827d7abf89a43194400e17a85"
BASE=f"https://raw.githubusercontent.com/limine-bootloader/limine/{REV}"
SECTOR=512
ESP="c12a7328-f81f-11d2-ba4b-00a0c93ec93b"

def guid(value):
    return uuid.UUID(value).bytes_le

def gpt(file,sectors,first,last,image_sha):
    disk_id=uuid.uuid5(uuid.NAMESPACE_URL,"reflex-v15:disk:"+image_sha)
    part_id=uuid.uuid5(uuid.NAMESPACE_URL,"reflex-v15:esp:"+image_sha)
    entries=bytearray(128*128)
    struct.pack_into("<16s16sQQQ72s",entries,0,guid(ESP),part_id.bytes_le,first,last,0,"Reflex v15".encode("utf-16le"))
    mbr=bytearray(SECTOR)
    struct.pack_into("<B3sB3sII",mbr,446,0,b"\x00\x02\x00",0xee,b"\xff\xff\xff",1,min(sectors-1,0xffffffff))
    mbr[510:]=b"\x55\xaa"
    file.write(mbr)
    for here,there,etable in ((1,sectors-1,2),(sectors-1,1,sectors-33)):
        header=bytearray(SECTOR)
        struct.pack_into("<8sIIIIQQQQ16sQIII",header,0,b"EFI PART",65536,92,0,0,here,there,34,sectors-34,
                         disk_id.bytes_le,etable,128,128,zlib.crc32(entries))
        struct.pack_into("<I",header,16,zlib.crc32(header[:92]))
        file.seek(here*SECTOR);file.write(header)
        file.seek(etable*SECTOR);file.write(entries)

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def acquire(out):
    out.mkdir(parents=True,exist_ok=True)
    for name in ("BOOTX64.EFI","LICENSE"):
        outpath=out/name
        if not outpath.exists():
            subprocess.run(["curl","--fail","--location","--silent","--show-error","--proto","=https",
                            "--proto-redir","=https","--retry","3",f"{BASE}/{name}","-o",outpath],check=True)
    if digest(out/"BOOTX64.EFI")!=SHA:raise ValueError("unexpected Limine EFI loader")
    return out

def package(kernel,out,upstream):
    upstream=acquire(upstream)
    if out.exists() or out.is_symlink():raise FileExistsError(out)
    # No disk opens, mount calls, firmware variables or block-device paths.
    out.parent.mkdir(parents=True,exist_ok=True)
    if not kernel.is_file():raise ValueError("expected an ELF file")
    mebibyte=1024**2
    partition_mib=max(64,(kernel.stat().st_size+mebibyte-1)//mebibyte+32)
    part_sectors=partition_mib*2048
    first=2048;last=first+part_sectors-1;sectors=last+2049
    env=dict(os.environ,MTOOLS_SKIP_CHECK="1",TZ="UTC",SOURCE_DATE_EPOCH="1704067200")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp=Path(tmp)
        media=tmp/"media.img"
        with media.open("xb") as f:
            f.truncate(sectors*512)
            gpt(f,sectors,first,last,digest(kernel))
        dst=str(media.resolve())+"@@"+str(first*512)
        def run(tool,*args):
            subprocess.run([tool,"-i",dst,*args],env=env,check=True)
        run("mformat","-F","-T",str(part_sectors),"-N","0x52465839","-v","REFLEX15","::")
        run("mmd","::/EFI","::/EFI/BOOT")
        cfg=tmp/"limine.conf"
        cfg.write_text("timeout: 0\n/Reflex 15\n    protocol: multiboot1\n    resolution: 800x600x32\n    path: boot():/KERNEL.ELF\n")
        for src,target in ((upstream/"BOOTX64.EFI","::/EFI/BOOT/BOOTX64.EFI"),(cfg,"::/limine.conf"),
                           (upstream/"LICENSE","::/LICENSE.LIM"),(kernel,"::/KERNEL.ELF")):
            run("mcopy",str(src),target)
        os.link(media,out)
    return dict(image_bytes=out.stat().st_size,sha256=digest(out),kernel_sha256=digest(kernel),limine_sha256=SHA)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kernel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True,help="new ordinary file")
    p.add_argument("--loader-dir",type=Path,required=True)
    a=p.parse_args()
    print(package(a.kernel,a.out,a.loader_dir),flush=True)
