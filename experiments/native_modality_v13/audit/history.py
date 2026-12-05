"""Audit computational provenance using the actual previously bound callees and checked semantics."""
from collections import defaultdict
from pathlib import Path
import json
from experiments.native_modality_v10.learn.oracle import value
from experiments.native_modality_v11.study.experiment import read,write
from experiments.native_modality_v12.verification.archive import collect,probes
from experiments.native_modality_v12.verification.symbolic import key,solve
from experiments.native_modality_v12.study.cohorts import all_cases as v12_cases

def expand(rows,callees):
    """Inline historical leaf calls, retaining eager arithmetic and immutable state pins."""
    out=[];indices={}
    def add(op,a=0,b=0,c=0):
        row=(op,a,b,c)
        if row not in indices:
            indices[row]=len(out);out.append(row)
        return indices[row]
    def graph(p,args,depth):
        ids=[]
        for op,a,b,c in p:
            if op in (1,2,3,4):i=add(op) if args is None else args[op-1]
            elif op==5:i=add(op,a)
            elif op==11:i=add(op,ids[a],ids[b],ids[c])
            elif op==12:
                if depth or a not in callees:raise ValueError("unresolved or nested callee")
                callee,last=callees[a]
                i=graph(callee,(ids[b],ids[c],add(5,0),add(5,last)),depth+1)
            else:i=add(op,ids[a],ids[b])
            ids.append(i)
        return ids[-1]
    result=graph(rows,None,0)
    if result!=len(out)-1:out.append(out[result])
    return tuple(out)

def historical(v10,v11,v12):
    sources=defaultdict(dict)
    for name,pool in collect(v10,v11).items():
        for (r,dep),ident in pool.items():
            sources[name].setdefault(expand(r,{0:(dep,0)} if dep else {}),ident)
    previous={c["id"]:c for c in v12_cases()}
    for c in previous.values():
        dep=c.get("prior_slot0")
        if c["rows"]:sources["v12_references"].setdefault(expand(c["rows"],{0:(dep,0)} if dep else {}),c["id"])
    for mode in range(7):
        for f in sorted((v12/"study"/str(mode)).glob("*.json.gz")):
            rec=read(f);dep=previous[rec["id"]].get("prior_slot0");ctx={0:(dep,0)} if dep else {}
            for i,c in rec["tx"]["candidates"].items():
                sources["v12_proposals"].setdefault(expand(c["rows"],ctx),f"{mode}/{f.stem}/{i}")
            if c:=rec["tx"]["selected"]:
                sources["v12_installed"].setdefault(expand(c["rows"],ctx),f"{mode}/{f.stem}")
    for f in sorted((v12/"machine/cohort").glob("*.json.gz")):
        rec=read(f);ctx={}
        for i,stage in enumerate(rec["stages"]):
            c=stage.get("selected")
            if c:
                # The six stored cohort leaves are pure; their saved LAST is unobservable.
                sources["v12_notebook_installed"].setdefault(expand(c["rows"],ctx),f"{f.stem}/stage-{i}")
                ctx[i]=(c["rows"],0)
    return sources

def audit(sources,goals):
    # goals maps IDs to a reference graph, call context and the scalar invocation's ACC convention.
    points=probes()
    def signature(r,zero):return tuple(value(r,x,y,0 if zero else a,last) for x,y,a,last in points)
    lookup=defaultdict(dict)
    for name,pool in sources.items():
        for r,origin in pool.items():
            for zero in (False,True):lookup[name,zero].setdefault(signature(r,zero),[]).append((r,origin))
    result={}
    for name,(rows,ctx,zero) in goals.items():
        target=expand(rows,ctx);sig=signature(target,zero);scopes={}
        for src,pool in sources.items():
            matches=[];unknown=[];different=[]
            possible=lookup[src,zero].get(sig,[])
            for r,origin in possible:
                if r==target:matches.append(origin);continue
                if len(r)>16 or len(target)>16:
                    # solve() verifies its original ABI row bounds. Preserve a visible unknown
                    # if a longer inlined graph survives the independent screen.
                    unknown.append(origin);continue
                proof=solve((target,),r,(),(),zero)
                if proof["status"]=="unsat":matches.append(origin)
                elif proof["status"]=="unknown":unknown.append(origin)
                else:different.append([origin,proof["point"]])
            scopes[src]=dict(excluded_on_scalar_screen=len(pool)-len(possible),equivalent=matches,
                             unchecked_or_unknown=unknown,additional_witnesses=different)
        result[name]=scopes
    return dict(unique_contextual_functions={k:len(v) for k,v in sources.items()},points=len(points),goals=result)

def run(v10,v11,v12):
    from ..study.panel import cases
    from experiments.native_modality_v10.learn.corpus import make_program
    goals={}
    for c in cases():
        if c["rows"]:
            callee=c.get("prior_slot0")
            goals[c["group"]]=(c["rows"],{0:(callee,0)} if callee else {},False)
    for n,expr in zip("PQR",("X Y * X -","X Y - X *","X Y + X *"),strict=True):
        goals["sequence-"+n]=(make_program(expr,0,0),{},True)
    sources=historical(v10,v11,v12)
    result=audit(sources,goals)
    from ..study.panel import answer
    for case in cases():
        if case["rows"] or case["ambiguous"] or case["group"] in result.get("missing_graph_screen",{}):continue
        points=probes()
        expected=[answer(case,*q) for q in points]
        groups={}
        for name,pool in sources.items():
            same=[origin for rows,origin in pool.items() if all(value(rows,*q)==w for q,w in zip(points,expected,strict=True))]
            groups[name]=dict(individually_refuted=len(pool)-len(same),finite_matches=same)
        result.setdefault("missing_graph_screen",{})[case["group"]]=groups
    result["scope"]="Exact signed scalar return and eager checked-overflow status; fixed callees. Later-stage scalar /run starts with ACC=0. Historical Qwen pretraining is unknown. Unrepresentable/unspecified outputs have no reference graph here."
    return result

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("v10","v11","v12","out"):p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--check",action="store_true");a=p.parse_args()
    res=run(a.v10,a.v11,a.v12)
    if a.check:assert res==read(a.out)
    else:write(a.out,res)
    print(res["unique_contextual_functions"])
    for k,v in res["goals"].items():print(k,{n:len(r["equivalent"]) for n,r in v.items() if r["equivalent"]})
