"""Fit projections for individual SSA instruction cells from pretrained hidden states."""
import argparse
import gzip
import json
from pathlib import Path
import random
import struct
import numpy as np
from safetensors.numpy import save_file,load_file
from ..abi.objects import extract
from ..infer.host import Features

FIELD,IMM,EQ,LE,LT,AND,OR,NOT=range(1,9)
PAD=-111
D=96
SEEDS=(42,91,137)
FORM={
"train":[["age is at least {} ms","has waited {} milliseconds or longer"],
         ["resource is at most {}","resource reading does not exceed {}"],
         ["the job is {}","the job class is {}"],["the event is {}","received a {} event"]],
"dev":[["age reaches {} ms"],["resource is no higher than {}"],["work class equals {}"],["event equals {}"]],
"held":[["{} milliseconds have already passed","the item has seen at least {} ms in the queue"],
        ["the resource gauge reads {} or lower","the observed load fits under a cap of {}"],
        ["{} work is under consideration","this is a request for {} work"],
        ["the wake was caused by {}","a {} is what prompted this check"]]}
CLASS={1:"interactive",2:"image",3:"indexing"}
EVENT={4:"failure",5:"input",7:"cancellation"}


def atom(kind,value,base,counts):
    k=(2,1,0,3)[kind]
    if kind<2:
        obj=(2,1)[kind]
        literal=-(100+8*obj+counts[obj])
        counts[obj]+=1
    else:
        literal=value
    op=(LE,LE,EQ,EQ)[kind]
    return [[FIELD,k,0,0],[IMM,literal,0,0],[op,base+1 if kind==0 else base,base if kind==0 else base+1,0]]


def program(law):
    a,x,b,y,comb=law
    counts={1:0,2:0}
    out=atom(a,x,0,counts)
    if comb=="not":return out+[[NOT,2,0,0]]
    if comb=="single":return out
    return out+atom(b,y,3,counts)+[[AND if comb=="and" else OR,2,5,0]]


def statement(law,split,form):
    a,x,b,y,comb=law
    def phrase(k,v):
        parts=FORM[split][k]
        val=CLASS[v] if k==2 else EVENT[v] if k==3 else v
        return parts[form%len(parts)].format(val)
    s=phrase(a,x)
    if comb=="not":
        s=(("reject the condition that " if form else "it is false that ") if split=="train" else "the opposite holds of this: ")+s
    if comb in ("and","or"):
        s+=(" and " if comb=="and" else " or ")+phrase(b,y)
    lead=("Report true when " if form==0 else "Test whether ") if split=="train" else ("Check this: " if form==0 else "Signal yes if ")
    return lead+s+"."


def panel(split):
    rng=random.Random({"train":7021,"dev":7022,"held":7023}[split])
    rows=[]
    for i in range({"train":96,"dev":18,"held":24}[split]):
        comb=("single","not","and","or")[i%4]
        a=(i//4)%4
        b=rng.choice([k for k in range(4) if k!=a])
        excluded={(0,3,"or"),(1,2,"and")}
        if split=="held" and i%4 in (2,3) and i%8>=4:
            a,b=(1,2) if comb=="and" else (0,3)
        if split!="held" and (a,b,comb) in excluded:b=0 if a else 1
        def value(k):
            if k==0:return rng.choice({"train":[7,11,17,29],"dev":[13,27],"held":[23,37,71]}[split])
            if k==1:return rng.choice({"train":[-7,1,5,11],"dev":[-3,13],"held":[-11,9,19]}[split])
            return rng.choice(list(CLASS if k==2 else EVENT))
        law=[a,value(a),b,value(b),comb]
        for j in range(1 if split=="dev" else 2):
            rows.append(dict(id=f"{split}-{i}-{j}",group=i,law=law,prompt=statement(law,split,j),
                             held_combination=(a,b,comb) in excluded))
    return rows


def labels(law):
    rows=program(law)
    return np.array((rows+[[PAD]*4]*(8-len(rows))),np.int32).reshape(-1)


def resolve(encoded,objects):
    rows=[]
    for data in np.array(encoded).reshape(-1,4).tolist():
        op,a,b,c=data
        if op==PAD:break
        if op==IMM and a<=-100:
            typ,idx=divmod(-a-100,8)
            matches=[o[1] for o in objects if o[0]==typ and o[2]>=0]
            if idx>=len(matches):return []
            a=matches[idx]
        rows.append([op,a,b,c])
    return rows


def valid(rows):
    if not 0<len(rows)<=12:return False
    types=[]
    for op,a,b,c in rows:
        if c!=0:return False
        if op in (FIELD,IMM):
            if b or (op==FIELD and not 0<=a<4):return False
            types.append(0)
        elif op in (EQ,LE,LT,AND,OR,NOT):
            if not 0<=a<len(types) or (op!=NOT and not 0<=b<len(types)):return False
            if op==NOT and b:return False
            want=int(op>=AND)
            if types[a]!=want or (op!=NOT and types[b]!=want):return False
            types.append(1)
        else:return False
    return types[-1]==1


def execute(rows,fields):
    vals=[]
    for op,a,b,_ in rows:
        if op==FIELD:v=fields[a]
        elif op==IMM:v=a
        elif op==EQ:v=vals[a]==vals[b]
        elif op==LE:v=vals[a]<=vals[b]
        elif op==LT:v=vals[a]<vals[b]
        elif op==NOT:v=not vals[a]
        elif op==AND:v=bool(vals[a] and vals[b])
        else:v=bool(vals[a] or vals[b])
        vals.append(int(v))
    return vals[-1]


def truth(law,fields):
    a,x,b,y,comb=law
    def test(k,v):
        return (fields[2]>=v,fields[1]<=v,fields[0]==v,fields[3]==v)[k]
    first=test(a,x)
    if comb=="single":return first
    if comb=="not":return not first
    return first and test(b,y) if comb=="and" else first or test(b,y)


def probes(law):
    limits=sorted({-1,0,1,*(v+d for v in (law[1],law[3]) for d in (-1,0,1))})
    from itertools import product
    return product((1,2,3),limits,limits,(1,4,5,7))


def pool(hidden):
    coords=(2*np.arange(D)+1)*hidden.shape[-1]//(2*D)
    v=hidden[:,coords]
    v=v/(1+np.abs(v))
    return np.r_[v[-1],v.mean(0),v.max(0)].astype("f")


def predict(feat,w,classes,objects):
    h=np.maximum(0,feat@w["random"])
    h/=max(float(np.sqrt(h@h)),1e-8)
    y=np.r_[feat,.2*h,1].astype("f")@w["coef"]
    cursor=0;cells=[]
    for options in classes:
        n=len(options)
        cells.append(options[0] if n==1 else options[int(y[cursor:cursor+n].argmax())])
        if n>1:cursor+=n
    return resolve(cells,objects)


def run(model,out,cache_path,stage):
    out.mkdir(parents=True,exist_ok=True)
    split={part:panel(part) for part in ("train","dev","held")}
    phrases=sorted({r["prompt"] for rows in split.values() for r in rows})
    if cache_path.exists():
        with np.load(cache_path) as c:
            assert list(c["prompts"])==phrases
            features=dict(zip(phrases,c["features"]))
    else:
        enc=Features(model)
        features={r:pool(enc.features(r)["hidden"]) for r in phrases}
        np.savez_compressed(cache_path,prompts=phrases,features=np.array(list(features.values())))
    train=split["train"]
    codes=np.stack([labels(r["law"]) for r in train])
    classes=[sorted({int(v) for v in col}) for col in codes.T]
    x=np.stack([features[r["prompt"]] for r in train])
    target=np.concatenate([codes[:,i,None]==opts for i,opts in enumerate(classes) if len(opts)>1],1)
    records={};summary={}
    for seed in SEEDS:
        path=out/f"{seed}.safetensors"
        if stage=="fit":
            random=np.random.default_rng(seed).standard_normal((3*D,128),dtype=np.float32)
            latent=np.maximum(0,x@random)
            latent/=np.linalg.norm(latent,axis=1,keepdims=True).clip(min=1e-8)
            z=np.c_[x,.2*latent,np.ones(len(x),dtype="f")]
            coef=z.T@np.linalg.solve(z@z.T+np.eye(len(z),dtype="f")*.02,target.astype("f"))
            save_file(dict(random=random,coef=coef),str(path))
        w=load_file(str(path));stats={}
        for part in ("dev","held"):
            rows=[]
            for r in split[part]:
                objs=extract(r["prompt"])
                gold=resolve(labels(r["law"]),objs)
                pp=list(probes(r["law"]))
                assert valid(gold) and all(execute(gold,f)==truth(r["law"],f) for f in pp)
                gen=predict(features[r["prompt"]],w,classes,objs)
                ok=valid(gen)
                mismatch=next((f for f in pp if execute(gen,f)!=truth(r["law"],f)),None) if ok else None
                rows.append(dict(**r,rows=gen,valid=ok,exact=ok and mismatch is None,checks=len(pp),first_error=mismatch))
            records[f"{seed}-{part}"]=rows
            stats[part]=dict(n=len(rows),valid=sum(r["valid"] for r in rows),exact=sum(r["exact"] for r in rows),
                             both_wordings=sum(all(r["exact"] for r in rows if r["group"]==g) for g in {r["group"] for r in rows}))
        summary[str(seed)]=stats
    selected=min(SEEDS,key=lambda s:(-summary[str(s)]["dev"]["exact"],s))
    w=load_file(str(out/f"{selected}.safetensors"))
    encoded=b"".join(a.tobytes() for a in (np.array([len(c) for c in classes],"<i4"),np.array(sum(classes,[]),"<i4"),w["random"].astype("<f4"),w["coef"].astype("<f4")))
    header=struct.pack("<4i",32,sum(map(len,classes)),w["coef"].shape[1],selected)
    if stage=="fit":(out/"predicate.bin").write_bytes(header+encoded)
    else: assert (out/"predicate.bin").read_bytes()==header+encoded
    summary.update(selected=selected,fixed_cells=sum(len(c)==1 for c in classes),total_cells=len(classes))
    clean=json.loads(json.dumps(records))
    if stage=="fit":
        (out/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
        (out/"records.json.gz").write_bytes(gzip.compress(json.dumps(clean,sort_keys=True).encode(),mtime=0))
        (out/"corpus.json.gz").write_bytes(gzip.compress(json.dumps(split,sort_keys=True).encode(),mtime=0))
    else:
        assert json.loads((out/"summary.json").read_bytes())==summary
        assert json.loads(gzip.decompress((out/"records.json.gz").read_bytes()))==clean
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","replay"))
    for name in ("model","out","cache"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    run(a.model,a.out,a.cache,a.stage)
