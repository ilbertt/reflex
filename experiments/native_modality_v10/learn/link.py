"""Fresh learned arithmetic callers over unfamiliar saved objects."""
import argparse
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file,save_file
from .corpus import make_program,objects, CALL
from .features import read
from .model import SEEDS,binary,decode,fit,tape
from .oracle import evaluate,sampled,value,MIN,MAX
from .study import load,report,write,recorded
from . import link_corpus as corpus

KINDS=["linked-square","linked-scale","linked-sum","linked-last"]


def external(path):
    lines=path.read_text().splitlines();assert len(lines)==4
    rows=[]
    for group in range(3):
        threshold=(3,5,-2)[group];below=group==2
        code="X A < ACC X + ACC ?" if below else "A X < ACC X + ACC ?"
        callee=make_program(code,threshold,0)
        for i,(name,line) in enumerate(zip(KINDS,lines,strict=True)):
            text=line.strip()
            expr,train,_=corpus.SPECS[name]
            for label,prompt in (("supported",train[0].format(a=3)),("independent",text)):
                rows.append(dict(id=f"link.{group}.{i}.{label}",group=name,kind=label,
                                 prompt=prompt,rows=make_program(expr,3,0),prior_slot0=callee,
                                 threshold=threshold,below=below,fold=name!="linked-last",ambiguous=False))
    return rows


def independent(row,inputs):
    x,y,acc,last=inputs
    passed=x<row["threshold"] if row["below"] else x>row["threshold"]
    gated=x if passed else 0
    name=row["group"]
    part=gated**2 if name=="linked-square" else 3*gated if name=="linked-scale" else gated
    if not MIN<=part<=MAX:return None
    answer=(last if name=="linked-last" else acc)+part
    return answer if MIN<=answer<=MAX else None


def study(out,features,requests,stage):
    out.mkdir(exist_ok=True,parents=True)
    ref=read(features)
    train,dev=corpus.cases("train"),corpus.cases("dev")
    held=external(requests)
    def save(name,data):
        if stage=="fit":write(out/name,data)
        else:assert load(out/name)==json.loads(json.dumps(data)),name
    save("corpus.json.gz",dict(train=train,dev=dev,held=held))
    x=np.stack([ref[r["prompt"]][0] for r in train])
    y=[tape(r["rows"],objects(r["prompt"])) for r in train]
    fits={}
    for seed in SEEDS:
        weights,classes=fit(x,y,seed)
        path=out/f"{seed}.safetensors"
        if stage=="fit":save_file(weights,str(path))
        else:
            old=load_file(str(path));assert old.keys()==weights.keys()
            for k,v in weights.items():np.testing.assert_array_equal(v,old[k])
        records={}
        for part,rows in (("train",train),("dev",dev),("held",held)):
            results=[]
            for r in rows:
                pred=decode(ref[r["prompt"]][0],weights,classes,objects(r["prompt"]))
                score=recorded(r,pred)
                if part=="held":
                    prev=r["prior_slot0"]
                    for fields in sampled(r):
                        assert value(r["rows"],*fields,prev)==independent(r,fields)
                    score.update(subset=r["kind"],called=any(n[0]==CALL for n in (pred["rows"] or [])),
                                 threshold=r["threshold"],below=r["below"])
                results.append(score)
            records[part]=results
        save(f"{seed}.json.gz",records)
        fits[str(seed)]={k:report(v) for k,v in records.items()}
        for s in ("supported","independent"):
            sub=[r for r in records["held"] if r["subset"]==s]
            fits[str(seed)][s]=dict(**report(sub),exact_with_call=sum(r["exact"] and r["called"] for r in sub),
                                    first_gate=sum(r["exact"] for r in sub if r["threshold"]==3))
    selected=min(SEEDS,key=lambda s:(-fits[str(s)]["dev"]["exact"],s))
    blob=binary(load_file(str(out/f"{selected}.safetensors")),classes)
    if stage=="fit":(out/"head.bin").write_bytes(blob)
    else:assert (out/"head.bin").read_bytes()==blob
    save("codec.json",classes)
    save("summary.json",dict(selected=selected,fits=fits))
    print("Selected",selected)
    for k,r in fits.items():
        print(k,{p:(r[p]["exact"],r[p]["n"]) for p in ("train","dev","supported","independent")},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("panel","fit","replay"))
    p.add_argument("--out",type=Path,required=True);p.add_argument("--features",type=Path)
    p.add_argument("--requests",type=Path,required=True)
    a=p.parse_args()
    if a.stage=="panel":write(a.out,corpus.cases("train")+corpus.cases("dev")+external(a.requests))
    else:study(a.out,a.features,a.requests,a.stage)
