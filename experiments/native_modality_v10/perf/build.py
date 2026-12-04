"""Build the native C profiler or a serial-only diagnostic using the same kernels and v9 head."""
import argparse
from pathlib import Path
import platform
import subprocess
from experiments.native_modality_v9.guest.build import build as guest_build

HERE=Path(__file__).resolve().parent
V9=HERE.parents[1]/"native_modality_v9"

def build_native(quant,out,cold=False):
    out.mkdir(parents=True,exist_ok=True)
    mac=platform.system()=="Darwin"
    prefix="_" if mac else ""
    section=".section __TEXT,__const" if mac else ".section .rodata"
    asm=[]
    for symbol,name in (("lm_weights","weights.bin"),("lm_vocab","vocab.bin")):
        asm.extend([section,".balign 64",f".globl {prefix}{symbol}",prefix+symbol+":",f'.incbin "{name}"'])
    source=out.resolve()/"data.S";source.write_text("\n".join(asm)+"\n")
    lib=out.resolve()/"v10-profiler.so"
    args=["clang","-O3","-march=native","-DV10_PROFILE","-ffp-contract=off","-fno-math-errno","-fPIC"]
    if cold:args.append("-DV10_COLD_DEFAULT")
    args+=["-dynamiclib","-fuse-ld=lld"] if mac else ["-shared","-lm"]
    subprocess.run([*args,"-I",str(quant.resolve()),"-I",str(V9/"infer"),str(HERE/"lm.c"),
                    str(V9/"infer/bpe.c"),str(source),"-o",str(lib)],cwd=quant,check=True)
    return lib

def build_guest(quant,evidence,out,cold=False,rowblock=False):
    return guest_build(out,sources=[V9/"abi/objects.c",V9/"abi/apply.c",HERE/"profile_bridge.c",
                                    V9/"infer/bpe.c",HERE/"lm.c",V9/"learn/head.c"],
                       includes=[V9/"abi",V9/"infer",evidence/"infer",V9/"learn",HERE],
                       assets=[f"lm_weights={quant}/weights.bin",f"lm_vocab={quant}/vocab.bin",
                               f"v9_head_weights={evidence}/learn/head.bin"],
                       extra_flags=["-mssse3","-fno-math-errno","-DV10_PROFILE"]+(["-DV10_COLD_DEFAULT"] if cold else [])+(["-DV10_ROW_BLOCK"] if rowblock else []))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",choices=("native","guest"));p.add_argument("--quant",type=Path,required=True)
    p.add_argument("--evidence",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cold",action="store_true",help="Disable inference prefix reuse at boot")
    p.add_argument("--rowblock",action="store_true",help="Test alternate four-row SSSE3 matrix kernel in guest")
    a=p.parse_args()
    print(build_native(a.quant,a.out,a.cold) if a.target=="native" else build_guest(a.quant,a.evidence,a.out,a.cold,a.rowblock))
