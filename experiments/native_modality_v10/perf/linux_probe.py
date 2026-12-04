"""Package an exact v9/v10 CPU-only benchmark. Runtime requires Linux/SSSE3, Python 3 and a C compiler."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tarfile
import tempfile

TRACE=("Set the maximum wait to 73 ms.","Set the maximum wait to 73 ms.",
       "Set the maximum wait to 17 ms.","Set the maximum wait",
       "Set the maximum wait to 73 ms.","Show me the current settings.")
HERE=Path(__file__).resolve().parent
ELF_SHA="019ac9dbc7192104463897ab2143faccedddb23979c2c0311b1ae3af7a33cdac"

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
    return h.hexdigest()

def pack(evidence,dest):
    root=HERE.parents[2]
    selected=list((root/"experiments/native_modality_v9/infer").joinpath(n) for n in ("lm.c","lm.h","bpe.c"))
    selected+=[root/"experiments/native_modality_v9/abi"/n for n in ("objects.c","v9.h")]
    selected+=[root/"experiments/native_modality_v9/learn"/n for n in ("head.c","head.h")]
    selected+=[HERE/n for n in ("lm.c","perf.h","linux_probe.c","linux_probe.py")]
    with tarfile.open(dest,"w:gz") as t:
        for p in selected: t.add(p,arcname=p.relative_to(root))
        for p in (evidence/"learn/head.bin",evidence/"infer/lm_layout.h",evidence/"infer/layout.json"):
            t.add(p,arcname="inputs/"+p.name)
    print("Probe source archive",dest.stat().st_size,sha(dest))

def region(image):
    import struct
    with image.open("rb") as f:
        header=f.read(52)
        assert header[:6]==b"\x7fELF\x01\x01"
        f.seek(struct.unpack_from("<I",header,32)[0])
        stride,n,idx=struct.unpack_from("<HHH",header,46)
        assert stride==40 and idx<n<64
        entries=[struct.unpack("<10I",f.read(stride)) for _ in range(n)]
        f.seek(entries[idx][4]);names=f.read(entries[idx][5])
    return next(e[4] for e in entries if names[e[0]:].split(b"\0",1)[0]==b".weights")

def extract(image,work,inputs):
    # Extract the exact signed W8 bytes from the published ELF with no second model download.
    assert sha(image)==ELF_SHA and image.stat().st_size==499061232
    layout=json.loads((inputs/"layout.json").read_bytes())
    off=region(image)
    with image.open("rb") as f:
        for name,n in (("weights.bin",496104448),("vocab.bin",2424816)):
            off=((off+63)//64)*64;f.seek(off)
            target=work/name
            with target.open("wb") as w:
                remaining=n
                while remaining:
                    data=f.read(min(remaining,1048576));assert data
                    w.write(data);remaining-=len(data)
            assert sha(target)==layout["files"][name];off+=n

def run(root,image,dest):
    assert platform.machine() in ("x86_64","amd64")
    inputs=root/"inputs"
    v=root/"experiments/native_modality_v9"
    perf=root/"experiments/native_modality_v10/perf"
    cpu={}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if not line.strip():break
        k,_,val=line.partition(":")
        if k.strip() in ("vendor_id","cpu family","model","model name","stepping","flags"):cpu[k.strip()]=val.strip()
    if "ssse3" not in cpu["flags"].split():raise RuntimeError("CPU does not expose SSSE3")
    compiler=shutil.which("clang") or shutil.which("gcc")
    if not compiler:raise RuntimeError("Install a C compiler to run this CPU benchmark.")
    dest.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tmp=Path(tmp)
        extract(image,tmp,inputs)
        asm=[]
        for sym,p in (("lm_weights",tmp/"weights.bin"),("lm_vocab",tmp/"vocab.bin"),("v9_head_weights",inputs/"head.bin")):
            asm.extend([".section .rodata",".balign 64",f".globl {sym}",sym+":",f'.incbin "{p.resolve()}"'])
        asm.append('.section .note.GNU-stack,"",@progbits')
        (tmp/"params.S").write_text("\n".join(asm)+"\n")
        binary=tmp/"probe"
        flags=["-O3","-mssse3","-ffp-contract=off","-fno-math-errno","-DV10_PROFILE"]
        args=[compiler,*flags]
        for folder in (v/"abi",v/"infer",v/"learn",perf,inputs):args+=["-I",str(folder)]
        subprocess.run([*args,str(perf/"lm.c"),str(v/"infer/bpe.c"),str(v/"abi/objects.c"),str(v/"learn/head.c"),
                        str(perf/"linux_probe.c"),str(tmp/"params.S"),"-lm","-o",str(binary)],check=True)
        results={}
        # Alternate measurement order across fresh processes; comparisons use 5 paired repetitions.
        for rep in range(5):
            for mode in (("cold","reuse") if rep%2==0 else ("reuse","cold")):
                out=subprocess.check_output([binary,mode],input="\n".join(TRACE)+"\n",text=True)
                rows=[json.loads(line) for line in out.splitlines()]
                assert len(rows)==len(TRACE)
                for i,(prompt,r) in enumerate(zip(TRACE,rows)):
                    r.update(index=i,rep=rep,prompt=prompt)
                    assert 0<sum(r["counters"][1:8])<=r["counters"][0]
                results.setdefault(mode,[]).extend(rows)
        for a,b in zip(results["cold"],results["reuse"],strict=True):
            for k in ("ids","objects","rows","digest"):assert a[k]==b[k],(k,a["prompt"])
    means={m:dict(requests=len(rows),median_prefill_ms=statistics.median(r["forward_ns"] for r in rows)/1e6,
                  median_trace_prefill_ms=statistics.median(sum(r["forward_ns"] for r in rows if r["rep"]==rep) for rep in range(5))/1e6,
                  tokens=sum(r["counters"][9] for r in rows),reused=sum(r["counters"][8] for r in rows))
           for m,rows in results.items()}
    meta=dict(machine=platform.machine(),kernel=platform.release(),cpu=cpu,compiler=subprocess.check_output([compiler,"--version"],text=True).splitlines()[0],
              flags=flags,image_sha256=ELF_SHA,summary=means)
    (dest/"native-linux.json.gz").write_bytes(gzip.compress(json.dumps(dict(metadata=meta,runs=results),sort_keys=True).encode(),mtime=0))
    (dest/"native-linux-summary.json").write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    print(means,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("pack");a.add_argument("--v9-evidence",type=Path,required=True);a.add_argument("--dest",type=Path,required=True)
    a=sub.add_parser("run");a.add_argument("--root",type=Path,required=True);a.add_argument("--image",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.cmd=="pack":pack(a.v9_evidence,a.dest)
    else:run(a.root.resolve(),a.image.resolve(),a.out.resolve())
