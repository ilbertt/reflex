"""Frozen same-support invariance, syntactic beam, and independent-example controls."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file,save_file
from .corpus import X,Y,ACC,LAST,IMM,ADD,SUB,MUL,LT,EQ,SELECT,CALL, SPEC,cases,objects,make_program
from .features import read
from .model import (ARMS,SEEDS,ZERO,POINTER,NEG_POINTER,STOP,DECLINE,decode,design,tape,lower,binary)
from .oracle import evaluate,typed,value
from .study import load,report,write

EXAMPLES=[(2,3,7,5),(-4,2,-3,8),(9,-2,4,-3)]


def second():
    text=Path(__file__).with_name("secondary.txt").read_text().splitlines()
    spec=[("X Y +",0,0),("X Y -",0,0),("X A * B +",4,9),("X Y < Y X ?",0,0),
          ("LAST X -",0,0),("ACC X X * +",0,0),("A X < ACC X B * + ACC ?",5,3),("",0,0)]
    rows=[]
    for i,((expr,a,b),line) in enumerate(zip(spec,text,strict=True)):
        number,word=line.split(". ",1);assert int(number)==i+1
        rows.append(dict(id=f"secondary.{i}",group=f"secondary.{i}",prompt=word,rows=make_program(expr,a,b),
                         fold=i in (5,6),prior_slot0=None,ambiguous=not expr))
    return rows


def alternate_numeric():
    # Familiar literal-bearing construction wording, new values including reversed mention order.
    return [dict(id="newnum."+name,group=name,prompt=train[0].format(a=31,b=47),
                 rows=make_program(expr,31,47),fold=name.startswith("fold_"),
                 prior_slot0=make_program("X Y +",0,0) if name=="call_add" else None,ambiguous=False)
            for name,(expr,train,_) in SPEC.items() if "{" in train[0]]


def paired_fit(x,targets,base,cats):
    z=design(x,base["random"]).astype('d')
    indices=defaultdict(list)
    for i,t in enumerate(targets):indices[tuple(t)].append(i)
    delta=[]
    for group in indices.values():
        for i,j in zip(group,group[1:]+group[:1]):delta.append(z[i]-z[j])
    y=np.asarray(targets)
    lab=np.concatenate([y[:,i,None]==opts for i,opts in enumerate(cats) if len(opts)>1],1)
    inp=np.concatenate([z,np.stack(delta)])
    lab=np.concatenate([lab,np.zeros_like(lab)]).astype('d')
    w=inp.T@np.linalg.solve(inp@inp.T+np.eye(len(inp))*.02,lab)
    return dict(random=base["random"],coef=w.astype('f'))


def stack_step(stack,sym,values,has_call):
    if sym in (X,Y,ACC,LAST,ZERO):return stack+(0,)
    if sym>=POINTER:
        neg=sym>=NEG_POINTER;idx=sym-(NEG_POINTER if neg else POINTER)
        if idx>=len(values) or neg and values[idx]==-2147483648:return None
        return stack+(0,)
    if sym==SELECT:
        if len(stack)<3 or stack[-3]!=1 or stack[-2]!=stack[-1]:return None
        return stack[:-3]+(stack[-1],)
    if sym in (ADD,SUB,MUL,LT,EQ,CALL):
        if len(stack)<2 or stack[-2:]!=(0,0) or (sym==CALL and not has_call):return None
        return stack[:-2]+(int(sym in (LT,EQ)),)
    return None


def candidates(weights,cats,feat,objs,has_call=False):
    # Near-ties in lower beam ranks depend on the sum order. Keep the portable
    # guest FP32 order, including its single scale multiply after normalization.
    random=weights["random"]
    h=np.maximum(0,np.cumsum(feat[:,None]*random,axis=0,dtype=np.float32)[-1])
    norm=np.sqrt(np.cumsum(h*h,dtype=np.float32)[-1])
    scale=np.float32(.4)/max(norm,np.float32(1e-8))
    x=np.r_[feat,h*scale,np.float32(1)]
    logits=np.cumsum(x[:,None]*weights["coef"],axis=0,dtype=np.float32)[-1]
    scores=[];offset=0
    for opts in cats:
        if len(opts)>1:
            block=logits[offset:offset+len(opts)];offset+=len(opts)
            scores.append(list(zip(opts, map(float,block))))
        else:scores.append([(opts[0],0.)])
    tails=[None]*(len(cats)+1);tails[-1]=0.
    for i in reversed(range(len(cats))):
        stop=dict(scores[i]).get(STOP)
        if stop is not None and tails[i+1] is not None:tails[i]=tails[i+1]+stop
    values=[v for t,v,a,b in objs if t==1 and a>=0]
    live=[(0.,(),())];final=[]
    for i,opts in enumerate(scores):
        next_live=[]
        for score,tokens,stack in live:
            for sym,change in opts:
                s=score+change
                if sym in (STOP,DECLINE):
                    if tails[i+1] is not None and ((sym==STOP and stack==(0,)) or (sym==DECLINE and i==0)):
                        final.append((s+tails[i+1],tokens+(sym,)))
                elif i<16:
                    new=stack_step(stack,sym,values,has_call)
                    if new is not None:next_live.append((s,tokens+(sym,),new))
        live=sorted(next_live,key=lambda v:(-v[0],v[1]))[:32]
        if not live:break
    unique=[];seen=set()
    for s,path in sorted(final,key=lambda v:(-v[0],v[1])):
        rows=lower(path,objs);key=str(rows)
        if key in seen:continue
        seen.add(key);unique.append(dict(rows=rows,score=s))
        if len(unique)==5:break
    return unique


def trial(row,outs):
    prior=row.get('prior_slot0')
    gold=row["rows"]
    if not outs:outs=[dict(rows=None,score=-1e30)]
    correct=[evaluate(o["rows"],row)["exact"] for o in outs]
    def match(o,n):
        if not gold or not o["rows"]:return 0
        return sum(value(o["rows"],*p,prior)==value(gold,*p,prior) for p in EXAMPLES[:n])
    picked={str(n):max(range(len(outs)),key=lambda i:match(outs[i],n)) for n in (0,1,3)}
    return dict(id=row["id"],group=row["group"],candidates=outs,correct=correct,selected=picked,
                valid=typed(outs[0]["rows"],prior),ceiling=any(correct),exact={k:bool(correct[i]) for k,i in picked.items()})


def totals(rows):
    return dict(n=len(rows),valid=sum(r["valid"] for r in rows),ceiling=sum(r["ceiling"] for r in rows),
                **{"feedback"+k:sum(r["exact"][k] for r in rows) for k in ("0","1","3")},
                groups_all=sum(all(r["exact"]["0"] for r in rows if r["group"]==g) for g in {r["group"] for r in rows}))


def diagnosis(program,row):
    gold=row["rows"]
    fixed={}
    if program is not None and all(j<len(program) and program[j][0]==IMM for j,p in enumerate(gold) if p[0]==IMM):
        for name,src,other in (("literals",program,gold),("structure",gold,program)):
            gm=[other[i] if p[0]==IMM and i<len(gold) and i<len(other) and gold[i][0]==IMM else p for i,p in enumerate(src)]
            fixed[name]=evaluate(gm,row)["exact"]
    return fixed


def study(out,support,held_features,ext_features,held,stage):
    train,dev=cases("train"),cases("dev")
    features=read(support)|read(held_features)|read(ext_features)
    targets=[tape(r["rows"],objects(r["prompt"])) for r in train]
    panels=dict(dev=dev,held=load(held),secondary=second(),numeric=alternate_numeric())
    folder=out/"secondary";folder.mkdir(exist_ok=True)
    stats={};diagnostics={}
    def save(name,data):
        if stage=="fit":write(folder/name,data)
        else:assert load(folder/name)==json_round(data),name
    for arm,index in (("foundation",0),("compact",1)):
        for seed in SEEDS:
            label=f"{arm}-{seed}";base=load_file(str(out/label/"head.safetensors"));cats=load(out/label/"codec.json")
            x=np.stack([features[r["prompt"]][index] for r in train])
            paired=paired_fit(x,targets,base,cats)
            path=folder/(label+".safetensors")
            if stage=="fit":save_file(paired,str(path))
            else:
                old=load_file(str(path));assert all(np.array_equal(old[k],v) for k,v in paired.items())
            for mode,w in (("original",base),("invariant",paired)):
                key=label+"-"+mode;data={}
                for part,rows in panels.items():
                    data[part]=[]
                    for r in rows:
                        feat=features[r["prompt"]][index];objs=objects(r["prompt"])
                        opts=candidates(w,cats,feat,objs,bool(r.get("prior_slot0")))
                        result=trial(r,opts)
                        raw=decode(feat,w,cats,objs)
                        result["raw_rows"]=raw["rows"]
                        result["raw_exact"]=evaluate(raw["rows"],r)["exact"]
                        if part=="held": result["diagnosis"]=diagnosis(raw["rows"],r)
                        data[part].append(result)
                scores={part:dict(**totals(rr),raw=sum(r["raw_exact"] for r in rr)) for part,rr in data.items()}
                stats[key]=scores
                save(key+".json.gz",data)
                print(key,{k:(z["raw"],z["feedback0"],z["feedback1"],z["feedback3"],z["ceiling"]) for k,z in scores.items()},flush=True)
                diagnostics[key]={n:dict(applicable=sum(n in r["diagnosis"] for r in data["held"]),
                                           exact=sum(bool(r["diagnosis"].get(n)) for r in data["held"]))
                                  for n in ("literals","structure")}
    selection={arm:min([k for k in stats if k.startswith(arm+"-")],
                       key=lambda k:(-stats[k]["dev"]["feedback0"],k.endswith("invariant"),int(k.split("-")[1])))
               for arm in ("foundation","compact")}
    for arm,key in selection.items():
        name,seed,mode=key.split("-")
        base=out/(name+"-"+seed)
        path=base/"head.safetensors" if mode=="original" else folder/(name+"-"+seed+".safetensors")
        image=binary(load_file(str(path)),load(base/"codec.json"))
        if stage=="fit":(folder/(arm+".bin")).write_bytes(image)
        else:assert image==(folder/(arm+".bin")).read_bytes()
    save("summary.json",dict(stats=stats,selection=selection,diagnostics=diagnostics));print("selected",selection,flush=True)


def json_round(obj):
    import json
    return json.loads(json.dumps(obj))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("fit","replay","panel"))
    for name in ("out","support","held-features","extra-features","held"):p.add_argument("--"+name,type=Path)
    a=p.parse_args()
    if a.stage=="panel":write(a.out,second()+alternate_numeric())
    else:study(a.out,a.support,a.held_features,a.extra_features,a.held,a.stage)
