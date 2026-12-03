"""Portable, typed, numerical feature bundle for offline reproduction of the action fits.

Arrays are ordinary float32/int32 values. Nothing in this archive is linked into the guest.
"""
import argparse
from pathlib import Path
import numpy as np
from experiments.native_modality_v9.bench.panel import cases
from .corpus import lawset
from .features import key
from .model import collapse


def requests(quantized):
    rows=(lawset("train")+lawset("dev") if quantized else [])+cases()
    return sorted(set(r["prompt"] for r in rows),key=key)


def pack(src,path,quantized):
    texts=requests(quantized)
    names=[key(text) for text in texts]
    matrices={k:[] for k in ("ends","raw","pre","ffn","energy")}
    positions=[0]
    with np.load(src/"metadata.npz",allow_pickle=False) as m:
        meta={k:m[k] for k in m}
    for name in names:
        with np.load(src/(name+".npz"),allow_pickle=False) as r:
            for k in matrices:matrices[k].append(r[k])
            positions.append(positions[-1]+len(r["ends"]))
            assert int(r["dim"])==int(meta["dim"])
    np.savez_compressed(path,keys=np.asarray(names,dtype="S64"),starts=np.array(positions,np.int32),
        **{k:np.concatenate(v) for k,v in matrices.items()},**meta)


def unpack(path,dest,quantized):
    from .model import idx,P,S
    names=[key(s) for s in requests(quantized)]
    dest.mkdir(exist_ok=True,parents=True)
    with np.load(path,allow_pickle=False) as m:
        expected={"keys","starts","ends","raw","pre","ffn","energy","dim","ffn_width","gain","eps"}
        if set(m)!=expected:raise ValueError("unexpected bundle schema")
        if m["keys"].tolist()!=[s.encode("ascii") for s in names]:raise ValueError("model-input hash set mismatch")
        offsets=m["starts"]
        if len(offsets)!=len(names)+1 or offsets[0]!=0 or not np.all((np.diff(offsets)>0)&(np.diff(offsets)<=128)):
            raise ValueError("invalid input lengths")
        # Cache each uncompressed array once before slicing.
        arrays={k:m[k] for k in ("ends","raw","pre","ffn","energy")}
        n=int(offsets[-1]);d=int(m["dim"]);width=int(m["ffn_width"])
        for k,shape in (("ends",(n,)),("raw",(n,P)),("pre",(n,P)),("ffn",(n,S)),("energy",(n,))):
            a=arrays[k]
            if a.shape!=shape or a.dtype!=np.dtype("int32" if k=="ends" else "float32") or not np.isfinite(a).all():
                raise ValueError("invalid cached tensor: "+k)
        if m["gain"].shape!=(d,):raise ValueError("invalid RMS scale")
        gain=m["gain"][idx(d,P)]
        np.savez(dest/"metadata.npz",dim=d,ffn_width=width,gain=m["gain"],eps=m["eps"])
        for name,a,b in zip(names,offsets[:-1],offsets[1:],strict=True):
            # collapse() gathers columns with advanced indexing. Preserve the resulting
            # column-major token matrices so CPU reductions use the original order.
            sample={k:np.asfortranarray(v[a:b]) if v.ndim==2 else v[a:b] for k,v in arrays.items()}
            np.savez_compressed(dest/(name+".npz"),dim=d,gain=gain,**sample)
    return len(names),n


def verify_source(source,cache,quantized,device):
    from experiments.native_modality_v9.infer.host import Features
    import torch
    torch.set_num_threads(2)
    ref=Features(source,quant=quantized,device=device)
    texts=requests(quantized)
    maximum=0.
    for i in np.linspace(0,len(texts)-1,6,dtype=int):
        text=texts[i];actual=collapse(ref.features(text),ref.gain,ref.eps)
        with np.load(cache/(key(text)+".npz"),allow_pickle=False) as saved:
            for kind in ("ends","raw","pre","ffn","energy"):
                np.testing.assert_allclose(actual[kind],saved[kind],rtol=1.e-5,atol=.0002,err_msg=kind)
                maximum=max(maximum,float(np.abs(actual[kind]-saved[kind]).max()))
    return dict(prompts=6,max_error=maximum)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["pack","unpack","verify-source"])
    p.add_argument("--kind",required=True,choices=["quant","float"])
    p.add_argument("--cache",type=Path,required=True);p.add_argument("--archive",type=Path)
    p.add_argument("--source",type=Path);p.add_argument("--device",default="mps")
    a=p.parse_args();q=a.kind=="quant"
    if a.stage=="pack":pack(a.cache,a.archive,q)
    elif a.stage=="unpack":print("Restored input/position counts:",*unpack(a.archive,a.cache,q))
    else:print(verify_source(a.source,a.cache,q,a.device))
