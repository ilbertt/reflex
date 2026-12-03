"""Build the freestanding serial machine; the linker seals embedded weights read-only."""
import argparse
import hashlib
from pathlib import Path
import os
import subprocess

HERE=Path(__file__).resolve().parent
V7=HERE.parents[1]/"native_modality_v7/guest"

def build(out, weights, neural=None, quantities=None, transform=None, measure_compiler=False):
    out=Path(out).resolve()
    weights=Path(weights).resolve()
    neural=Path(neural or HERE.parent/"neural").resolve()
    out.mkdir(parents=True,exist_ok=True)
    flags=["--target=i386-unknown-none","-march=i686","-msse2","-mfpmath=sse","-mstackrealign",
           "-ffp-contract=off","-O2","-ffreestanding","-fno-builtin","-fno-pic","-fno-stack-protector",
           "-fno-asynchronous-unwind-tables","-ffunction-sections","-fdata-sections",
           "-I",neural,"-I",weights]
    compiler=os.environ.get("CLANG","clang")
    if measure_compiler:
        flags.append("-DV8_MEASURE_COMPILER")
    linker=os.environ.get("LD_LLD","ld.lld")
    (out/"weights.S").write_text('.section .weights,"a"\n.balign 16\n.globl v8_weights\nv8_weights:\n.incbin "weights.bin"\n')
    sources=[(V7/"boot.S","traps.o"),(HERE/"entry.S","entry.o"),(HERE/"terminal.c","terminal.o"),
             (HERE/"memory.c","memory.o"),(HERE/"publish.c","publish.o"),(out/"weights.S","weights.o")]
    for name in ("features","hash","inference"):
        sources.append((neural/(name+".c"),"nn_"+name+".o"))
    if quantities:
        flags+=["-DV8_QUANTITIES","-I",Path(quantities).resolve()]
    if transform:
        t=Path(transform).resolve()
        flags+=["-DV8_TRANSFORM","-I",t]
        sources.extend([(t/"trans.c","tx_forward.o"),(t/"trans_data.S","tx_data.o")])
    objects=[]
    for src,name in sources:
        o=out/name
        subprocess.run([compiler,*flags,"-c",src,"-o",o],check=True,
                       cwd=Path(transform).resolve() if name=="tx_data.o" else weights)
        objects.append(o)
    image=out/"reflex-v8.elf"
    subprocess.run([linker,"-m","elf_i386","--build-id=none","--gc-sections","-T",HERE/"image.ld",
                    "-Map",out/"link.map","-o",image,*objects],check=True)
    return image

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--neural",type=Path)
    p.add_argument("--quantities",type=Path,help="Directory containing optional quantity.h")
    p.add_argument("--transform-dir",type=Path)
    p.add_argument("--measure-compiler",action="store_true",help="instrument just the synchronous numerical COMMIT")
    a=p.parse_args()
    image=build(a.out_dir,a.weights,a.neural,a.quantities,a.transform_dir,a.measure_compiler)
    print(image,image.stat().st_size,hashlib.sha256(image.read_bytes()).hexdigest())
