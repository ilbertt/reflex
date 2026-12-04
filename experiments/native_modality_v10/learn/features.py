"""Store offline pretrained feature banks; these files never enter the guest."""
import argparse
import json
import gzip
from pathlib import Path
import numpy as np
from experiments.native_modality_v7.learning.model import language, read_base
from experiments.native_modality_v9.infer.native import Native
from .corpus import cases
from .model import qpool


def encode(prompts,lib,base,out,verify=False):
    net=Native(lib)
    frozen=read_base(base)
    q=[];c=[];ids=[]
    for i,text in enumerate(prompts):
        r=net.features(text)
        q.append(qpool(r["hidden"]))
        c.append(language(text,0,frozen))
        ids.append(len(r["ids"]))
        if i%50==0:print("encoded",i,"/",len(prompts),flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    values=dict(prompts=prompts,q=np.stack(q),c=np.stack(c),tokens=np.asarray(ids,dtype="i4"))
    if verify:
        with np.load(out,allow_pickle=False) as stored:
            for name,array in values.items(): np.testing.assert_array_equal(stored[name],array,err_msg=name)
        print("Verified",len(prompts),"fresh source embeddings",flush=True)
    else:
        np.savez_compressed(out,**values)


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return {str(k):(v,c,int(n)) for k,v,c,n in zip(f["prompts"],f["q"],f["c"],f["tokens"],strict=True)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib",required=True,type=Path);p.add_argument("--base",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path);p.add_argument("--extra",type=Path)
    p.add_argument("--verify-existing",action="store_true")
    opts=p.parse_args()
    all_rows=cases("train")+cases("dev")
    if opts.extra:
        payload=opts.extra.read_bytes()
        all_rows=json.loads(gzip.decompress(payload) if opts.extra.suffix==".gz" else payload)
    encode(sorted({r["prompt"] for r in all_rows}),opts.lib,opts.base,opts.out,opts.verify_existing)
