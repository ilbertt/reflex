"""Build the freestanding x86-64 kernel and a Multiboot 1 loadable ELF container."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/"native_modality_v9"/"guest"
WORKSPACE=HERE.parents[1]/"native_modality_v10"/"machine"

def build(out,sources=(),includes=(),assets=(),fixture=False,extra_flags=(),firmware_layout=False):
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    compiler=os.environ.get("CLANG","clang")
    linker=os.environ.get("LD_LLD","ld.lld")
    objcopy=os.environ.get("LLVM_OBJCOPY","llvm-objcopy")
    includes=[Path(item).resolve() for item in includes]
    flags=["--target=x86_64-unknown-none","-march=x86-64","-msse2","-mno-red-zone","-mcmodel=small",
           "-ffp-contract=off","-O2","-ffreestanding","-fno-builtin","-fno-pic","-fno-stack-protector",
           "-fno-asynchronous-unwind-tables","-ffunction-sections","-fdata-sections",*extra_flags,"-I",HERE,"-I",HERE.parent,"-I",HERE.parents[1]/"native_modality_v11","-I",WORKSPACE,"-I",BASE]
    if firmware_layout:flags.append("-DV9_FIRMWARE_LAYOUT")
    for folder in includes: flags+=["-I",folder]
    files=[(BASE/name,name.split(".")[0]+".o") for name in ("entry.S",)]
    files.extend(((WORKSPACE/"platform.c","platform.o"),(WORKSPACE/"conformance.c","conformance.o"),
                  (HERE/"table.c","table.o"),(HERE/"notebook.c","notebook.o"),(HERE/"workspace.c","workspace.o"),(HERE/"session.c","session.o"),(HERE/"terminal.c","terminal.o")))
    if fixture: files.append((HERE.parents[1]/"native_modality_v11"/"machine"/"fixture.c","model_fixture.o"))
    files.extend((Path(p).resolve(),f"model_{i}.o") for i,p in enumerate(sources))
    if assets:
        assembly=[]
        for i,spec in enumerate(assets):
            sym,path=spec.split("=",1)
            if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*",sym):raise ValueError("invalid assembler symbol")
            source=Path(path).resolve(strict=True)
            relative=f"asset-{i}.bin"
            dest=out/relative
            if dest.exists() or dest.is_symlink():
                if not dest.is_symlink(): raise ValueError(f"{dest} already exists")
                dest.unlink()
            dest.symlink_to(source)
            assembly.extend(['.section .weights,"a",@progbits','.balign 64',f'.globl {sym}',sym+':',
                             f'.incbin "{relative}"',f'.globl {sym}_end',sym+'_end:'])
        asset_source=out/"assets.S"
        asset_source.write_text("\n".join(assembly)+"\n")
        files.append((asset_source,"model_assets.o"))
    objects=[]
    for src,name in files:
        obj=out/name
        subprocess.run([compiler,*flags,"-c",src,"-o",obj],cwd=out,check=True)
        objects.append(obj)
    kernel=out/"kernel64.elf"
    load_flags=["--defsym=V9_LOAD_BASE=0x1000000"] if firmware_layout else []
    subprocess.run([linker,"-m","elf_x86_64",*load_flags,"--build-id=none","--gc-sections","-T",BASE/"layout.ld",
                    "-Map",out/"kernel.map","-o",kernel,*objects],check=True)
    image=out/("reflex-v14-mechanism.elf" if fixture else "reflex-v14.elf")
    subprocess.run([objcopy,"-O","elf32-i386","--strip-all",kernel,image],check=True)
    return image

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--source",action="append",default=[])
    p.add_argument("--include",action="append",default=[])
    p.add_argument("--asset",action="append",default=[])
    p.add_argument("--flag",action="append",default=[])
    p.add_argument("--firmware-layout",action="store_true",help="link at 16 MiB and require full E820 coverage")
    p.add_argument("--fixture",action="store_true",help="build a conformance image with fixed proposal fixtures")
    a=p.parse_args()
    image=build(a.out_dir,a.source,a.include,a.asset,a.fixture,a.flag,a.firmware_layout)
    with image.open("rb") as f: sha=hashlib.sha256(f.read()).hexdigest()
    print(image,image.stat().st_size,sha)
