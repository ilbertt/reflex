"""Boat-only: verify all programs through independent restricted text and R16 paths."""
import argparse
from collections import Counter
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

from experiments.native_modality_v16.study import oracle, score
from .examples import train, directed

HERE=Path(__file__).resolve().parent
V16=HERE.parents[1]/"native_modality_v16"
FREEZE=json.loads((HERE/"freeze.json").read_text())
HASH=lambda data:hashlib.sha256(data).hexdigest()
BYTE={"lines","spaces","line_prefix"}

# Operand roles describe encoded fields, not observed target answers.
ROLES={
    1:"ref_dst",2:"dst ref",3:"dst",4:"value",5:"dst literal",
    6:"dst value value",7:"dst value value",8:"dst value value",
    9:"dst value value",10:"dst value value",11:"dst source",
    12:"dst function argument",13:"return",14:"branch",15:"predicate branch",
    16:"ref_dst length kind",17:"ref",18:"dst ref index",19:"ref index value",
    20:"dst value value",21:"dst value value"
}

def graph(rows):
    heads={0}
    edges=[]
    calls=[]
    types=[]
    for pc,(op,a,b,c) in enumerate(rows):
        role=ROLES[op].split()
        types.append(role+["unused"]*(3-len(role)))
        if op in (12,13,14,15) and pc+1<len(rows): heads.add(pc+1)
        if op in (12,14,15):
            target=a if op==14 else b
            heads.add(target)
            edges.append([pc,target,{12:"call",14:"jump",15:"zero"}[op]])
            if op==12:calls.append([pc,target,c,a])
        if op not in (13,14) and pc+1<len(rows):
            edges.append([pc,pc+1,"resume" if op==12 else "next"])
    starts=sorted(heads)
    ends=starts[1:]+[len(rows)]
    blocks=list(zip(starts,ends))
    return dict(blocks=blocks,edges=[e for e in edges if e[0]+1 in ends],
                operand_roles=types,calls=calls)

def examples(name,partition):
    byte=name in BYTE
    shown=([([2,10,4,0],5),([0,255,32,10],-4),([32,10,10,5],11)]
           if byte else [([2,-3,4,0],5),([9,0,-12,7],-4),([6,10,3,-8,2],11)])
    # Keep lengths and signed magnitudes bounded for every oracle.
    fixed=([[],[0],[255],[10],[13,10],[0,255,10],[32]*64,list(range(64))] if byte else
           [[],[0],[-13],[3,7],[5,-1,5],[-5,0,2,2,9,-2],list(range(63,-1,-1)),[4]*64])
    rng=random.Random("reflex17/"+name+"/"+partition)
    pairs=shown+[(x,rng.randint(-2500,2500)) for x in fixed]
    while len(pairs)<43:
        n=rng.randint(0,64)
        xs=[rng.choice([10,32,0,rng.randrange(256)]) if byte else
            rng.choice([0,rng.randrange(-60,61),rng.randrange(-60,61)]) for _ in range(n)]
        item=xs,rng.randint(-2500,2500)
        if item not in pairs:pairs.append(item)
    assert len({(tuple(x),s) for x,s in pairs})==43
    return pairs

def tasks(root):
    # The v16 matching key is an independently authored task ID. The
    # correspondence is behavioral, not a syntax-directed Python compiler.
    src=root/"coder/generations.json"
    files=json.loads((V16/"results/files.json").read_text())
    assert HASH(src.read_bytes())==files["coder/generations.json"]
    approved=score.evaluate(src.parent)
    assert approved["correct"]==15
    training=train()
    for family,(program,source,fn,write,prompts) in training.items():
        for i,prompt in enumerate(prompts):
            yield "train",family,i,prompt,source,program,fn,write,"synthetic"
    teachers={}
    for record,result in zip(json.loads(src.read_text()),approved["rows"],strict=True):
        if result["status"]!="correct":continue
        family=result["goal"]
        source=re.sub(r'^' + '```' + r'(?:python|py)?\s*|\s*' + '```' + r'$',"",record["text"].strip(),flags=re.I)
        teacher=(oracle.PROGRAMS[family],source,
                 lambda x,s,g=family:oracle.reference(g,x,s)[0],family=="wallet")
        teachers.setdefault(family,teacher)
        yield "train",family,result["wording"],record["prompt"],source,*teacher[0:1],*teacher[2:],"coder"
    frozen=directed()
    for split,panels in FREEZE.items():
        for family,prompts in panels.items():
            if split=="wording":
                sample=(training[family] if family in training else teachers[family])[:4]
            else: sample=frozen[family]
            program,source,fn,write=sample
            for i,prompt in enumerate(prompts):
                yield split,family,i,prompt,source,program,fn,write,"independent"

def engines(tmp):
    # Capture an actual bounded VM trace as a separate build, then demand
    # identical charge and outcomes to the unmodified execution engine.
    abi=V16/"abi"
    src=(abi/"vm.c").read_text()
    match="const int *row=p->rows[pc++];"
    assert src.count(match)==1
    instrumented="int pc_trace[50000];\n"+src.replace(match,"pc_trace[*used]=pc;\n        "+match)
    (tmp/"trace.c").write_text(instrumented)
    for name,file in [("machine",abi/"vm.c"),("trace",tmp/"trace.c")]:
        subprocess.run([os.environ.get("CC","cc"),"-std=c11","-O2","-fPIC","-shared",
                        "-I",str(abi),str(file),"-o",str(tmp/(name+".so"))],check=True)
    lib=C.CDLL(str(tmp/"trace.so"))
    return (oracle.machine(tmp/"machine.so"),oracle.machine(tmp/"trace.so"),
            (C.c_int*50000).in_dll(lib,"pc_trace"))

def audit(data):
    summary={}
    previous=set()
    prior_ids=set()
    for split in ("train","dev","test","wording"):
        part=[p for p in data if p["split"]==split]
        assert part
        sequences={tuple(r[0] for r in p["rows"]) for p in part}
        families={p["family"] for p in part}
        if split=="wording":
            assert sequences<=previous and families<=prior_ids
        else:
            assert not sequences&previous,(split,"opcode overlap",sequences&previous)
            assert not families&prior_ids
        summary[split]=dict(requests=len(part),families=sorted(families),opcode_sequences=len(sequences),
            distinct_numeric=len({json.dumps(p["rows"]) for p in part}),
            cases=sum(map(lambda p:len(p["cases"]),part)),
            min_rows=min(len(p["rows"]) for p in part),max_rows=max(len(p["rows"]) for p in part),
            sources=dict(Counter(p["provenance"] for p in part)))
        previous.update(sequences)
        prior_ids.update(families)
    for field in ("prompt","id"):
        assert len({p[field].strip().lower() for p in data})==len(data),field
    return summary

def build(root,out):
    if not __debug__: raise RuntimeError("Enable assertions for verification")
    out.mkdir(exist_ok=True,parents=True)
    data=[]
    with tempfile.TemporaryDirectory() as work:
        run,trace,pcs=engines(Path(work))
        for split,family,i,prompt,source,rows,fn,write,origin in tasks(root):
            key=f"{split}.{family}.{i}"
            assert 0<len(rows)<=40 and all(len(r)==4 and all(-16<=k<=63 for k in r) for r in rows),key
            ast=score.parse(source)
            results=[]
            costs=[]
            for xs,state in examples(family,split):
                val=fn(xs,state)
                want=val,val if write else state
                m=score.Machine(xs,state)
                got=m.block(ast)
                assert got==want and m.xs==xs,(key,"text",xs,state,want,got)
                native=run(rows,xs,state)
                rc,y,s,after,fuel=native
                assert not rc and (y,s)==want and after==xs,(key,"native",xs,state,want,native)
                if not results:
                    assert trace(rows,xs,state)==native
                    history=list(pcs[:fuel])
                    assert history[0]==0 and all(0<=pc<len(rows) for pc in history)
                costs.append(fuel)
                results.append([xs,state,*want])
            data.append(dict(id=key,family=family,split=split,prompt=prompt,text=source,rows=rows,
                             cases=results,provenance=origin,trace=history,steps=costs,
                             domain="u8" if family in BYTE else "i32",**graph(rows)))
    summary=audit(data)
    for step in json.loads((HERE/"guest.json").read_text())["steps"]:
        pair,=[p for p in data if p["id"]==step["id"]]
        assert pair["prompt"]==step["request"] and pair["cases"][0][2]==step["probe_result"]
    pairs=out/"pairs.json"
    pairs.write_text(json.dumps(data,sort_keys=True,separators=(",",":"))+"\n")
    result=dict(pairs_sha256=HASH(pairs.read_bytes()),requests=len(data),
                checks=sum(len(d["cases"]) for d in data),panels=summary)
    (out/"audit.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps(result))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("v16",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    build(args.v16,args.out)
